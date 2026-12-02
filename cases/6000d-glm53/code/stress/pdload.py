#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: a one-off experiment: keeps long-running requests on the decode ranks while the prefill stress runs. Not part of the method.
# Replace for your environment: nothing, unless you repeat that experiment.
"""Decode load for the prefill single stress in the full stack (2026-11-27). Runs INSIDE the container on the prefill node,
detached, beside code/stress/pstress_pd.py. Puts PER_RANK long-running requests on every decode rank and keeps them decoding
while the prefill levels run, so the prefill engines are measured with a busy decode engine behind them.
Every load request is a real PD request (same body to one prefill engine and to the decode engine, same bootstrap room,
routed_dp_rank fixed): prompt = a prefix of the request set that the warm pass left in the prefill cache + that entry's
tail, MAX_NEW_TOKENS output tokens (ignore_eos), not streamed. Request j goes to decode rank j % RANKS.
Which prefixes: CTX_MEAN = the replay's mean context in decode at that level (the decode single stress aligns its batches
to it the same way). A load request's context grows by its output, so over its life it averages prompt + MAX_NEW_TOKENS / 2:
the prompts (prefix + tail) are the entries nearest to CTX_MEAN - MAX_NEW_TOKENS / 2, as many as keep their mean within
CTX_TOL of that. They are used in turn, so a prefix may serve several load requests. A pair whose prefill copy is refused
is sent once more. Entry i goes to prefill engine i % E, where
the warm pass put its prefix.
A prefill engine has CONC load requests in their launch at a time; a request leaves its launch when the prefill engine
has answered (hand-over done) or after PACE s, whichever comes first.
Prints "READY {json}" once every load request has left its launch (handed_over = prefill answers by then) and "DONE {json}" at the
end: when STOP_FILE appears, HOLD s after the start, or when all load requests have finished by themselves. Leaving closes
the connections, which aborts the requests still decoding. Records in OUTDIR/TAG.load.json. The runner does not rely on
READY: it reads the decode engine's own count of running requests."""

import argparse, asyncio, json, os, time
import numpy as np


def js(x):
    return ",".join(map(str, x.tolist()))


async def run(a):
    import aiohttp

    flat = np.load(a.prompts, mmap_mode="r").reshape(-1)
    S = [tuple(x) for x in json.load(open(a.set))]
    pf = a.prefill.split(",")
    bp = [int(x) for x in a.boot_port.split(",")]
    E = len(pf)
    assert len(bp) == E, "--boot-port needs one port per prefill engine"
    po = [0]
    for pre, _ in S:
        po.append(po[-1] + pre)
    free0 = po[-1]
    free = flat.shape[0] - free0
    cur = [a.tail_base % free]

    def tail(
        m,
    ):  # the next m tokens of the free region (wraps at its end), as pstress_pd.py
        c = cur[0]
        cur[0] = (c + m) % free
        if c + m <= free:
            return js(flat[free0 + c : free0 + c + m])
        return (
            js(flat[free0 + c : free0 + free])
            + ","
            + js(flat[free0 : free0 + c + m - free])
        )

    M = (
        a.ctx_mean - a.max_new_tokens // 2
    )  # a load request's context averages prompt + half its output over its life
    cand = sorted(
        (i for i in range(len(S)) if S[i][0] > 0), key=lambda i: (abs(sum(S[i]) - M), i)
    )
    n = 0
    acc = 0
    for k, i in enumerate(cand, 1):
        acc += sum(S[i])
        if abs(acc / k - M) <= a.ctx_tol * M:
            n = k
    if not n:
        raise SystemExit(
            "Error: no prefix of the set within %.0f %% of the prompt mean %d"
            % (100 * a.ctx_tol, M)
        )
    use = cand[:n]
    K = a.per_rank * a.ranks
    plan = [(use[j % n], j % a.ranks) for j in range(K)]
    byrank = [[sum(S[i]) for i, r in plan if r == q] for q in range(a.ranks)]
    ctx = [sum(S[i]) for i, _ in plan]
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + a.key}
    room = [
        int(time.time()) % 1000000 * 10000 + 9000
    ]  # pstress_pd.py counts up from the start of the same block of 10,000
    recs = []
    dtasks = []
    ptasks = []
    t_start = time.time()
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=60, sock_read=a.read_timeout
    )
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=timeout
    ) as s:
        sems = [asyncio.Semaphore(a.conc) for _ in range(E)]

        async def dec(rec, data):
            try:
                async with s.post(a.decode + "/generate", data=data, headers=hdr) as r:
                    txt = await r.read()
                    rec["t1"] = time.time()
                    rec["status"] = r.status
                    if r.status == 200:
                        m = json.loads(txt).get("meta_info") or {}
                        rec["out"] = m.get("completion_tokens")
                        rec["pt"] = m.get("prompt_tokens")
                        rec["ct"] = m.get("cached_tokens")
                    else:
                        rec["err"] = "decode " + txt[:200].decode("utf-8", "replace")
            except asyncio.CancelledError:
                rec["cut"] = True
                raise
            except Exception as ex:  # noqa: BLE001
                rec["t1"] = time.time()
                rec["status"] = -1
                rec["err"] = "decode " + repr(ex)[:200]

        async def pfpost(rec, url, data):
            try:
                async with s.post(url + "/generate", data=data, headers=hdr) as r:
                    txt = await r.read()
                    rec["pf_status"] = r.status
                    rec["t_pf"] = time.time()
                    if r.status != 200:
                        rec["err"] = "prefill " + txt[:200].decode("utf-8", "replace")
            except asyncio.CancelledError:
                raise
            except Exception as ex:  # noqa: BLE001
                rec["pf_status"] = -1
                rec["err"] = "prefill " + repr(ex)[:200]

        async def one(j, i, rk):
            e = i % E
            pre, tl = S[i]
            rec = dict(j=j, i=i, e=e, rank=rk, ctx=pre + tl, err=None)
            recs.append(rec)
            async with sems[
                e
            ]:  # CONC load requests per prefill engine are in their launch at a time
                for attempt in (1, 2):
                    room[0] += 1
                    base = (
                        '"input_ids":[%s],"sampling_params":{"max_new_tokens":%d,"temperature":0.0,"ignore_eos":true},"stream":false,"bootstrap_host":"%s","bootstrap_port":%d,"bootstrap_room":%d,"rid":"%s-%d"'
                        % (
                            js(flat[po[i] : po[i] + pre])
                            + ("," + tail(tl) if tl else ""),
                            a.max_new_tokens,
                            a.boot_host,
                            bp[e],
                            room[0],
                            a.tag,
                            room[0],
                        )
                    )
                    rec["t0"] = time.time()
                    dt = asyncio.ensure_future(
                        dec(rec, ("{" + base + ',"routed_dp_rank":%d}' % rk).encode())
                    )
                    pt = asyncio.ensure_future(
                        pfpost(rec, pf[e], ("{" + base + "}").encode())
                    )
                    await asyncio.wait(
                        [pt], timeout=a.pace
                    )  # the slot is free when the prefill engine has answered, at the latest after PACE s
                    if (
                        attempt == 1 and pt.done() and rec.get("pf_status") != 200
                    ):  # refused by the prefill engine: its decode copy would wait for a KV that never comes; send the pair once more
                        dt.cancel()
                        await asyncio.gather(dt, return_exceptions=True)
                        rec["first_try"] = rec["err"]
                        rec["err"] = None
                        for q in ("pf_status", "t_pf", "cut", "status", "t1"):
                            rec.pop(q, None)
                        continue
                    dtasks.append(dt)
                    ptasks.append(pt)
                    break

        launch = asyncio.ensure_future(
            asyncio.gather(*[one(j, i, rk) for j, (i, rk) in enumerate(plan)])
        )
        over = lambda: time.time() - t_start >= a.hold or os.path.exists(a.stop_file)
        while not launch.done() and not over():
            await asyncio.sleep(0.5)
        t_ready = time.time()
        ho = sum(1 for r in recs if r.get("pf_status") == 200)
        bad = (
            repr(launch.exception())[:200]
            if launch.done() and not launch.cancelled() and launch.exception()
            else None
        )
        print(
            ("READY " if launch.done() and not bad else "NOTREADY ")
            + json.dumps(
                dict(
                    tag=a.tag,
                    n=K,
                    sent=len(dtasks),
                    handed_over=ho,
                    launch_error=bad,
                    seconds=t_ready - t_start,
                    per_rank=a.per_rank,
                    ranks=a.ranks,
                    distinct_prefixes=n,
                    ctx_target=a.ctx_mean,
                    prompt_target=M,
                    prompt_mean=sum(ctx) / K,
                    ctx_mean_over_life=sum(ctx) / K + a.max_new_tokens / 2.0,
                    retried=sum(1 for r in recs if r.get("first_try")),
                    ctx_mean_by_rank=[
                        min(sum(v) / len(v) for v in byrank),
                        max(sum(v) / len(v) for v in byrank),
                    ],
                    max_new_tokens=a.max_new_tokens,
                    ended_already=sum(1 for t in dtasks if t.done()),
                    errs=[r["err"] for r in recs if r["err"]][:3],
                )
            ),
            flush=True,
        )
        while not over() and not (launch.done() and all(t.done() for t in dtasks)):
            await asyncio.sleep(1.0)
        t_end = time.time()
        why = (
            "stop file"
            if os.path.exists(a.stop_file)
            else ("hold time over" if t_end - t_start >= a.hold else "all finished")
        )
        for t in [launch] + ptasks + dtasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(launch, *ptasks, *dtasks, return_exceptions=True)
    fin = [r for r in recs if r.get("status") == 200 and r.get("out") and r.get("t_pf")]
    tp = [(r["t1"] - r["t_pf"]) / r["out"] * 1000.0 for r in fin]
    print(
        "DONE "
        + json.dumps(
            dict(
                tag=a.tag,
                n=K,
                why=why,
                held_s=t_end - t_ready,
                finished=len(fin),
                cut=sum(1 for r in recs if r.get("cut")),
                failed=sum(1 for r in recs if r["err"]),
                first_finished_after_s=(
                    min(r["t1"] for r in fin) - t_ready if fin else None
                ),
                ms_per_token_of_finished=(sum(tp) / len(tp) if tp else None),
                errs=[r["err"] for r in recs if r["err"]][:3],
            )
        ),
        flush=True,
    )
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(
        dict(args=vars(a), records=recs),
        open(os.path.join(a.outdir, a.tag + ".load.json"), "w"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefill", required=True)
    p.add_argument("--boot-host", required=True)
    p.add_argument("--boot-port", required=True)
    p.add_argument("--decode", required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--per-rank", type=int, required=True)
    p.add_argument("--ctx-mean", type=int, required=True)
    p.add_argument("--ctx-tol", type=float, required=True)
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--conc", type=int, required=True)
    p.add_argument("--pace", type=float, required=True)
    p.add_argument("--hold", type=float, required=True)
    p.add_argument("--stop-file", required=True)
    p.add_argument("--tail-base", type=int, default=0)
    p.add_argument("--read-timeout", type=float, default=3600.0)
    p.add_argument("--tag", default="load")
    p.add_argument("--outdir", default=".")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
