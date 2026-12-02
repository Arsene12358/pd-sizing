#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: prefill stress client against one standalone prefill engine.
# Replace for your environment: the endpoint, the prompt format and the 256-token grid.
"""Prefill single stress against ONE STANDALONE prefill engine with the request mix of the workload (pstress_sa.py with a
request SET instead of one shape; 2026-11-27). Runs INSIDE the container on the node. The engine answers /generate itself
with 1 output token and writes its own prefix cache.
SET = JSON list of [prefix, tail]: a request = `prefix` tokens that are in the cache (sent once in the warm pass; multiple
of 256) + `tail` tokens never sent before, so exactly the tail is computed. prefix 0 = a whole prompt of `tail` tokens never
sent before (a cold request). The pairs come from the dataset replay (code/pdsize/pset.py): cached and uncached tokens of the
requests the client sends, so small increments and cold prompts appear in their real proportion.
  --mode warm : every prefix once, WARMC in flight
  --mode loop : closed loop, CONC requests in flight for DURATION s, the workers walk the set in turn; figures over
                [SKIP, DURATION]: requests/s, uncached tokens/s (= the token throughput), latency (= first-token time)
Token source: rows of the prompt file. Entry i owns its own rows for the prefix (as many rows as the prefix needs); tails
are cut one after another from the rows behind them, so no tail repeats inside a run.
Prints "RESULT {json}"; records in OUTDIR/TAG.pset.json.
usage: pstress_set.py --url URL --key KEY --prompts prompts.npy --set pset.json --conc 8 --duration 60 --skip 15 --flush --warm --tag T --outdir D"""

import argparse, asyncio, json, os, time
import numpy as np

SP = '"sampling_params":{"max_new_tokens":1,"temperature":0.0,"ignore_eos":true}'


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q / 100.0 * len(v)))] if v else None


def js(x):
    return ",".join(map(str, x.tolist()))


async def run(a):
    import aiohttp

    P = np.load(a.prompts, mmap_mode="r")
    n, L = P.shape
    S = [tuple(x) for x in json.load(open(a.set))]
    K = len(S)
    rows = []
    nxt = 0  # entry i -> first row of its prefix
    for pre, _ in S:
        rows.append(nxt)
        nxt += -(-pre // L)
    free0 = nxt * L
    free = n * L - free0  # tails come from the flat region behind the prefix rows
    assert free > max(t for _, t in S), (
        "prompt file too short: %d rows of %d tokens, %d rows hold the prefixes"
        % (n, L, nxt)
    )
    flat = P.reshape(-1)
    cur = [a.tail_base % free]
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + a.key}
    recs = []
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=60, sock_read=a.read_timeout
    )

    def prefix(i):
        return flat[rows[i] * L : rows[i] * L + S[i][0]]

    def tail(m):  # the next m tokens of the free region (wraps at its end)
        c = cur[0]
        cur[0] = (c + m) % free
        if c + m <= free:
            return js(flat[free0 + c : free0 + c + m])
        return (
            js(flat[free0 + c : free0 + free])
            + ","
            + js(flat[free0 : free0 + c + m - free])
        )

    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=timeout
    ) as s:

        async def post(ids, rec):
            body = ('{"input_ids":[%s],%s}' % (ids, SP)).encode()
            rec["t0"] = time.time()
            try:
                async with s.post(a.url + "/generate", data=body, headers=hdr) as r:
                    txt = await r.read()
                    rec["t1"] = time.time()
                    rec["status"] = r.status
                    if r.status == 200:
                        m = json.loads(txt).get("meta_info", {})
                        rec["pt"] = m.get("prompt_tokens") or 0
                        rec["ct"] = m.get("cached_tokens") or 0
                    else:
                        rec["err"] = txt[:200].decode("utf-8", "replace")
            except Exception as ex:  # noqa: BLE001
                rec["t1"] = time.time()
                rec["status"] = -1
                rec["err"] = repr(ex)[:200]
            recs.append(rec)
            return rec

        async def counters():
            try:
                async with s.get(a.url + "/v1/loads?include=core", headers=hdr) as r:
                    lo = json.loads(await r.read()).get("loads") or []
                    return dict(
                        t=time.time(),
                        unc=sum(
                            x.get("total_prefill_uncached_tokens") or 0 for x in lo
                        ),
                        busy_us=[x.get("total_prefill_busy_us") or 0 for x in lo],
                    )
            except Exception:  # noqa: BLE001
                return None

        if a.flush:
            async with s.post(a.url + "/flush_cache", headers=hdr) as r:
                print("flush_cache", r.status, flush=True)
        warm = None
        if a.mode == "warm" or a.warm:
            sem = asyncio.Semaphore(a.warmc)
            tw = time.time()

            async def w(i):
                async with sem:
                    await post(js(prefix(i)), dict(phase="warm", i=i))

            await asyncio.gather(*[w(i) for i in range(K) if S[i][0] > 0])
            dt = time.time() - tw
            W = [x for x in recs if x["phase"] == "warm"]
            ok = [x for x in W if x["status"] == 200]
            unc = sum(x["pt"] - x["ct"] for x in ok)
            warm = dict(
                n=len(W),
                ok=len(ok),
                in_flight=a.warmc,
                seconds=dt,
                uncached_tok_s=unc / max(1e-9, dt),
                uncached_tokens=unc,
                errs=[x.get("err") for x in W if x["status"] != 200][:3],
            )
        if a.mode == "warm":
            print(
                "RESULT " + json.dumps(dict(tag=a.tag, mode="warm", set_n=K, warm=warm))
            )
            return
        pjs = {i: js(prefix(i)) for i in range(K) if S[i][0] > 0}
        t_start = time.time()
        w0 = t_start + a.skip
        w1 = t_start + a.duration
        cs = {}

        async def sample():
            await asyncio.sleep(a.skip)
            cs["a"] = await counters()
            await asyncio.sleep(max(0.0, w1 - time.time()))
            cs["b"] = await counters()

        async def worker(k):
            j = k * K // a.conc  # the workers start evenly spread over the set
            while time.time() < w1:
                i = j % K
                j += 1
                pre, tl = S[i]
                await post(
                    (pjs[i] + "," + tail(tl)) if pre else tail(tl),
                    dict(phase="loop", w=k, i=i, pre=pre, tail=tl),
                )

        await asyncio.gather(sample(), *[worker(k) for k in range(a.conc)])
    M = [x for x in recs if x["phase"] == "loop"]
    ok = [x for x in M if x["status"] == 200]
    W = [x for x in ok if w0 <= x["t1"] <= w1]
    win = max(1e-9, w1 - w0)
    lat = sorted(x["t1"] - x["t0"] for x in W)
    nl = len(lat)
    unc = [x["pt"] - x["ct"] for x in W]
    ca, cb = cs.get("a"), cs.get("b")
    res = dict(
        tag=a.tag,
        mode="loop",
        set_n=K,
        set_uncached_mean=sum(t for _, t in S) / K,
        set_cold_share=sum(1 for p, _ in S if p == 0) / K,
        conc=a.conc,
        duration=a.duration,
        skip=a.skip,
        n_sent=len(M),
        n_ok=len(ok),
        n_err=len(M) - len(ok),
        n_in_window=len(W),
        req_s=len(W) / win,
        uncached_tok_s=sum(unc) / win,
        input_tok_s=sum(x["pt"] for x in W) / win,
        uncached_mean=(sum(unc) / len(unc) if unc else None),
        lat_mean=(sum(lat) / nl if nl else None),
        lat_p50=pct(lat, 50),
        lat_p90=pct(lat, 90),
        lat_p99=pct(lat, 99),
        cached_ok_share=(
            sum(1 for x in W if x["ct"] == x["pre"]) / len(W) if W else None
        ),
        cached_short=sum(1 for x in W if x["ct"] < x["pre"]),
        engine_uncached_tok_s=(
            (cb["unc"] - ca["unc"]) / (cb["t"] - ca["t"]) if ca and cb else None
        ),
        engine_busy=(
            [
                (y - x) / 1e6 / (cb["t"] - ca["t"])
                for x, y in zip(ca["busy_us"], cb["busy_us"])
            ]
            if ca and cb
            else None
        ),
        warm=warm,
        errs=[x.get("err") for x in M if x["status"] != 200][:3],
        lat_q=(
            [round(lat[min(nl - 1, int(i * nl / 1000))], 3) for i in range(1001)]
            if nl
            else None
        ),
    )
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(
        dict(
            result=res,
            records=[{k: v for k, v in x.items() if k != "err"} for x in recs],
        ),
        open(os.path.join(a.outdir, a.tag + ".pset.json"), "w"),
    )
    print("RESULT " + json.dumps(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--mode", choices=["warm", "loop"], default="loop")
    p.add_argument("--conc", type=int, required=True)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--skip", type=float, required=True)
    p.add_argument(
        "--warm", action="store_true", help="loop mode: send every prefix once first"
    )
    p.add_argument("--warmc", type=int, default=2)
    p.add_argument("--flush", action="store_true", help="empty the prefix cache first")
    p.add_argument("--tail-base", type=int, default=0)
    p.add_argument("--read-timeout", type=float, default=900.0)
    p.add_argument("--tag", default="pset")
    p.add_argument("--outdir", default=".")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
