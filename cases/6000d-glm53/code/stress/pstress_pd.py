#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: prefill stress client in the full PD stack: every request goes to one prefill engine and to the decode engine, one output token.
# Replace for your environment: the PD pairing protocol (SGLang bootstrap room, routed_dp_rank) and the token-id prompts on /generate.
"""Prefill single stress IN THE FULL STACK with the request mix of the workload (pstress_set.py with the decode engine
attached; 2026-11-27). Runs INSIDE the container on the prefill node. The prefill engines are the end-to-end ones (PD prefill
mode, same launch line); every request is a real PD request: the same body goes to one prefill engine and to the decode engine
(same bootstrap room; the decode copy carries routed_dp_rank, ranks in turn), 1 output token, not streamed. A request is done
when the decode engine answers = first-token time WITH the KV hand-over and the first decode step. No router, no aiperf.
SET = JSON list of [prefix, tail] (code/pdsize/pset.py): `prefix` tokens that are in the cache (sent once in the warm pass) + `tail`
tokens never sent before; prefix 0 = a cold request. Entry i goes to engine i % E; each engine's entries are walked in a
shuffled order (the set is sorted by size; --seed), so every stretch of a level carries the mix of the whole set.
  --mode warm : every prefix once (PD request, 1 output token), WARMC in flight per engine; an engine with 3 failures gets no more
  --mode loop : closed loop, CONC in flight PER ENGINE for DURATION s; figures over [SKIP, DURATION], mean over the engines
Tokens: the flattened prompt file; prefixes packed from its start, tails cut one after another from the region behind.
Prints "RESULT {json}" (t_w0 / t_w1 = the window, epoch s); records in OUTDIR/TAG.ppd.json."""

import argparse, asyncio, json, os, random, time
import numpy as np

SP = '"sampling_params":{"max_new_tokens":1,"temperature":0.0,"ignore_eos":true},"stream":false'


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q / 100.0 * len(v)))] if v else None


def js(x):
    return ",".join(map(str, x.tolist()))


async def run(a):
    import aiohttp

    flat = np.load(a.prompts, mmap_mode="r").reshape(-1)
    S = [tuple(x) for x in json.load(open(a.set))]
    K = len(S)
    pf = a.prefill.split(",")
    bp = [int(x) for x in a.boot_port.split(",")]
    E = len(pf)
    assert len(bp) == E, "--boot-port needs one port per prefill engine"
    po = [0]  # entry i -> start of its prefix
    for pre, _ in S:
        po.append(po[-1] + pre)
    free0 = po[-1]
    free = flat.shape[0] - free0  # tails come from the region behind the prefixes
    assert free > max(t for _, t in S), (
        "prompt file too short: %d tokens, %d hold the prefixes"
        % (flat.shape[0], free0)
    )
    cur = [a.tail_base % free]
    room = [int(time.time()) % 1000000 * 10000]
    rank = [0]
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + a.key}
    recs = []
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=60, sock_read=a.read_timeout
    )

    def prefix(i):
        return flat[po[i] : po[i] + S[i][0]]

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

        async def pd(e, ids, rec):
            room[0] += 1
            rank[0] += 1
            rk = rank[0] % a.ranks
            base = (
                '"input_ids":[%s],%s,"bootstrap_host":"%s","bootstrap_port":%d,"bootstrap_room":%d,"rid":"%s-%d"'
                % (ids, SP, a.boot_host, bp[e], room[0], a.tag, room[0])
            )
            rec.update(e=e, t0=time.time(), err=None)

            async def pre():
                try:
                    async with s.post(
                        pf[e] + "/generate",
                        data=("{" + base + "}").encode(),
                        headers=hdr,
                    ) as r:
                        txt = await r.read()
                        rec["pf_status"] = r.status
                        rec["t_pf"] = time.time()
                        if r.status != 200:
                            rec["err"] = "prefill " + txt[:200].decode(
                                "utf-8", "replace"
                            )
                except Exception as ex:  # noqa: BLE001
                    rec["pf_status"] = -1
                    rec["err"] = "prefill " + repr(ex)[:200]

            async def dec():
                try:
                    async with s.post(
                        a.decode + "/generate",
                        data=("{" + base + ',"routed_dp_rank":%d}' % rk).encode(),
                        headers=hdr,
                    ) as r:
                        txt = await r.read()
                        rec["t1"] = time.time()
                        rec["status"] = r.status
                        if r.status == 200:
                            m = json.loads(txt).get("meta_info") or {}
                            rec["pt"] = m.get("prompt_tokens")
                            rec["ct"] = m.get("cached_tokens")
                        else:
                            rec["err"] = "decode " + txt[:200].decode(
                                "utf-8", "replace"
                            )
                except Exception as ex:  # noqa: BLE001
                    rec["t1"] = time.time()
                    rec["status"] = -1
                    rec["err"] = "decode " + repr(ex)[:200]

            await asyncio.gather(pre(), dec())
            rec["ok"] = rec.get("status") == 200 and rec.get("pf_status") == 200
            recs.append(rec)
            return rec

        async def counters():
            out = []
            for u in pf:
                try:
                    async with s.get(u + "/v1/loads?include=core", headers=hdr) as r:
                        lo = json.loads(await r.read()).get("loads") or []
                        out.append(
                            dict(
                                t=time.time(),
                                unc=sum(
                                    x.get("total_prefill_uncached_tokens") or 0
                                    for x in lo
                                ),
                                busy_us=[
                                    x.get("total_prefill_busy_us") or 0 for x in lo
                                ],
                            )
                        )
                except Exception:  # noqa: BLE001
                    out.append(None)
            return out

        if a.flush:
            for u in pf:
                async with s.post(u + "/flush_cache", headers=hdr) as r:
                    print("flush_cache", u, r.status, flush=True)
        mine = [
            [i for i in range(K) if i % E == e] for e in range(E)
        ]  # the entries of each engine
        for e in range(E):
            random.Random(a.seed + e).shuffle(mine[e])
        if a.mode == "warm":
            tw = time.time()
            bad = [0] * E

            async def w(e, sem, i):
                async with sem:
                    if bad[e] >= 3:
                        return  # the engine keeps failing: stop feeding it
                    r = await pd(
                        e, js(prefix(i)), dict(phase="warm", i=i, pre=S[i][0], tail=0)
                    )
                    if not r["ok"]:
                        bad[e] += 1

            async def weng(e):
                sem = asyncio.Semaphore(a.warmc)
                t = time.time()
                await asyncio.gather(*[w(e, sem, i) for i in mine[e] if S[i][0] > 0])
                return time.time() - t

            secs = await asyncio.gather(*[weng(e) for e in range(E)])
            dt = time.time() - tw
            ok = [x for x in recs if x["ok"]]
            tok = sum(x["pre"] for x in ok)
            print(
                "RESULT "
                + json.dumps(
                    dict(
                        tag=a.tag,
                        mode="warm",
                        set_n=K,
                        engines=E,
                        n=sum(1 for q, _ in S if q > 0),
                        sent=len(recs),
                        ok=len(ok),
                        in_flight_per_engine=a.warmc,
                        seconds=dt,
                        seconds_per_engine=secs,
                        tokens=tok,
                        tok_s_per_engine=tok / max(1e-9, dt) / E,
                        prefix_tokens_per_engine=[
                            sum(S[i][0] for i in mine[e]) for e in range(E)
                        ],
                        cached_reported=sum(x.get("ct") or 0 for x in ok),
                        errs=[x["err"] for x in recs if not x["ok"]][:3],
                    )
                )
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

        async def worker(e, k):
            m = mine[e]
            j = (
                k * len(m) // a.conc
            )  # the workers of an engine start evenly spread over its entries
            while time.time() < w1:
                i = m[j % len(m)]
                j += 1
                pre, tl = S[i]
                await pd(
                    e,
                    (pjs[i] + "," + tail(tl)) if pre else tail(tl),
                    dict(phase="loop", w=k, i=i, pre=pre, tail=tl),
                )

        await asyncio.gather(
            sample(),
            *[worker(e, k) for e in range(E) for k in range(a.conc) if mine[e]],
        )
    M = [x for x in recs if x["phase"] == "loop"]
    ok = [x for x in M if x["ok"]]
    win = max(1e-9, w1 - w0)
    W = [x for x in ok if w0 <= x["t1"] <= w1]
    lat = sorted(x["t1"] - x["t0"] for x in W)
    nl = len(lat)
    rep = (
        all(x.get("pt") is not None and x.get("ct") is not None for x in W) and nl > 0
    )  # the decode answer reports prompt and cached tokens
    unc = [(x["pt"] - x["ct"]) if rep else x["tail"] for x in W]
    ca, cb = cs.get("a"), cs.get("b")
    plat = sorted(x["t_pf"] - x["t0"] for x in W if x.get("t_pf"))
    per = []
    for e in range(E):
        We = [x for x in W if x["e"] == e]
        c0 = ca[e] if ca else None
        c1 = cb[e] if cb else None
        per.append(
            dict(
                url=pf[e],
                n=len(We),
                req_s=len(We) / win,
                uncached_tok_s=sum(
                    (x["pt"] - x["ct"]) if rep else x["tail"] for x in We
                )
                / win,
                planned_tok_s=sum(x["tail"] for x in We) / win,
                engine_uncached_tok_s=(
                    (c1["unc"] - c0["unc"]) / (c1["t"] - c0["t"]) if c0 and c1 else None
                ),
                engine_busy=(
                    [
                        (y - x) / 1e6 / (c1["t"] - c0["t"])
                        for x, y in zip(c0["busy_us"], c1["busy_us"])
                    ]
                    if c0 and c1
                    else None
                ),
                lat_mean=(sum(x["t1"] - x["t0"] for x in We) / len(We) if We else None),
            )
        )
    eng = [p["engine_uncached_tok_s"] for p in per]
    res = dict(
        tag=a.tag,
        mode="loop",
        set_n=K,
        set_uncached_mean=sum(t for _, t in S) / K,
        seed=a.seed,
        engines=E,
        conc=a.conc,
        duration=a.duration,
        skip=a.skip,
        t_w0=w0,
        t_w1=w1,
        n_sent=len(M),
        n_ok=len(ok),
        n_err=len(M) - len(ok),
        n_in_window=len(W),
        req_s=len(W) / win / E,
        uncached_tok_s=sum(unc) / win / E,
        uncached_src=("decode answer" if rep else "planned tails"),
        uncached_mean=(sum(unc) / len(unc) if unc else None),
        lat_mean=(sum(lat) / nl if nl else None),
        lat_p50=pct(lat, 50),
        lat_p90=pct(lat, 90),
        lat_p99=pct(lat, 99),
        pf_lat_mean=(sum(plat) / len(plat) if plat else None),
        cached_ok_share=(
            (sum(1 for x in W if x["ct"] == x["pre"]) / len(W)) if rep else None
        ),
        cached_short=(sum(1 for x in W if x["ct"] < x["pre"]) if rep else None),
        engine_uncached_tok_s=(
            sum(eng) / E if all(v is not None for v in eng) else None
        ),
        per_engine=per,
        errs=[x["err"] for x in M if not x["ok"]][:3],
        lat_q=(
            [round(lat[min(nl - 1, int(i * nl / 1000))], 3) for i in range(1001)]
            if nl
            else None
        ),
    )
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(
        dict(result=res, records=recs),
        open(os.path.join(a.outdir, a.tag + ".ppd.json"), "w"),
    )
    print("RESULT " + json.dumps(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefill", required=True)
    p.add_argument("--boot-host", required=True)
    p.add_argument("--boot-port", required=True)
    p.add_argument("--decode", required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--key", required=True, help="API key of the engines")
    p.add_argument("--prompts", required=True, help="token file from build_prompts.py")
    p.add_argument("--set", required=True)
    p.add_argument("--mode", choices=["warm", "loop"], default="loop")
    p.add_argument("--conc", type=int, default=0)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--skip", type=float, default=0.0)
    p.add_argument("--warmc", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--flush", action="store_true")
    p.add_argument("--tail-base", type=int, default=0)
    p.add_argument("--read-timeout", type=float, default=1800.0)
    p.add_argument("--tag", default="ppd")
    p.add_argument("--outdir", default=".")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.mode == "loop" and not (a.conc > 0 and a.duration > a.skip >= 0):
        p.error("loop mode needs --conc, --duration and --skip")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
