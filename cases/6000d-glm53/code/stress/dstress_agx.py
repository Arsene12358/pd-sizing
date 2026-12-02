#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: decode stress client: waves of B requests on every decode rank with workload-length contexts and long outputs; TPOT is read while all of them decode.
# Replace for your environment: rank targeting (routed_dp_rank), the KV pool arithmetic (pool, reserve) and the PD pairing.
"""Decode single stress with AgentX-length contexts (sizing work of 2026-11-24, step 3). Runs INSIDE the container on the
prefill node. One wave = RANKS x B requests, B on every decode rank; the context lengths are drawn from a set taken from
the dataset dry run (weight = output length), the wave's mean context is held within TOL of TARGET, and the longest
requests go to the emptiest rank so that every rank's KV pool holds its requests (prompt + RESERVE each). Every request
is a real PD request sent directly to one prefill engine and to the decode engine (same bootstrap room; the decode copy
carries routed_dp_rank and streams), OUT output tokens. Prompt k = a slice of the flattened prompt file.
  --mode warm : every prompt of the set once with 1 output token (fills the prefill engines' caches)
  --mode wave : one wave; window = latest first chunk .. earliest last chunk (all requests decoding);
                per request TPOT = time / tokens inside the window; decode /v1/loads polled every 2 s
                --counts c0,c1,..  an UNEVEN wave: rank i gets ci requests (instead of --b on every rank)
                --pf-conc K        at most K requests per prefill engine between "sent" and "first token" (the host-memory
                                   loader of a prefill engine has 3 slots; more concurrent read-backs end the engine)
Prints "RESULT {json}" (fits=false when no draw fits the KV pools); records in OUTDIR/TAG.dsa.json.
usage: dstress_agx.py --mode wave --set dset.json --prompts prompts.npy --key KEY --ranks 16 --pool P --reserve R --b 3 --target 171000 --tol 0.05 --out-len 9000 --prefill URL,URL --boot-port P,P
       --boot-host IP --decode URL --tag T --outdir D"""

import argparse, asyncio, json, os, random, re, statistics as st, time
import numpy as np

NUM = re.compile(rb"\s*(\d+)")
KEY = b'"completion_tokens":'


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q / 100.0 * len(v)))] if v else None


async def run(a):
    import aiohttp

    flat = np.load(a.prompts, mmap_mode="r").reshape(-1)
    lens = (
        sorted(json.load(open(a.set)))
        if a.set.endswith(".json")
        else [int(x) for x in a.set.split(",")]
    )
    lens = [
        x + 32 if x % 256 == 0 else x for x in lens
    ]  # a prompt that ends ON the 256-token grid is recomputed whole when sent again (the engine resumes below a seen prompt's end)
    off = [0]
    for x in lens:
        off.append(off[-1] + x)
    assert off[-1] <= flat.shape[0], "prompt file too short: need %d tokens" % off[-1]
    pf = a.prefill.split(",")
    bp = [int(x) for x in a.boot_port.split(",")]
    eng = lambda k: k % len(pf)  # a prompt always goes to the same prefill engine
    ids = lambda k: ",".join(map(str, flat[off[k] : off[k + 1]].tolist()))
    hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + a.key}
    room = [int(time.time()) % 1000000 * 10000]
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=60, sock_read=a.read_timeout
    )
    gates = [asyncio.Semaphore(a.pf_conc) for _ in pf]
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=timeout
    ) as s:

        async def pd(k, rank, out_len, rec):
            e = eng(k)
            await gates[e].acquire()
            held = [True]

            def release():
                if held[0]:
                    held[0] = False
                    gates[e].release()

            room[0] += 1
            base = (
                '"input_ids":[%s],"sampling_params":{"max_new_tokens":%d,"temperature":0.0,"ignore_eos":true,"stream_interval":%d},"stream":true,"bootstrap_host":"%s","bootstrap_port":%d,"bootstrap_room":%d,"rid":"%s-%d"'
                % (
                    ids(k),
                    out_len,
                    a.stream_interval,
                    a.boot_host,
                    bp[e],
                    room[0],
                    a.tag,
                    room[0],
                )
            )
            rec.update(
                k=k,
                rank=rank,
                eng=e,
                length=lens[k],
                t_send=time.time(),
                ts=[],
                ns=[],
                err=None,
            )

            async def pre():
                try:
                    async with s.post(
                        pf[e] + "/generate",
                        data=("{" + base + "}").encode(),
                        headers=hdr,
                    ) as r:
                        await r.read()
                        rec["pf_status"] = r.status
                        rec["t_pf"] = time.time()
                except Exception as ex:  # noqa: BLE001
                    rec["err"] = "prefill " + repr(ex)[:200]

            async def dec():
                last = 0
                try:
                    async with s.post(
                        a.decode + "/generate",
                        data=("{" + base + ',"routed_dp_rank":%d}' % rank).encode(),
                        headers=hdr,
                    ) as r:
                        rec["status"] = r.status
                        if r.status != 200:
                            rec["err"] = (await r.text())[:300]
                            return
                        async for raw in r.content:
                            if not raw.startswith(b"data:") or raw.startswith(
                                b"data: [DONE]"
                            ):
                                continue
                            i = raw.rfind(KEY)
                            if i < 0:
                                continue
                            n = int(NUM.match(raw, i + len(KEY)).group(1))
                            if n > last:
                                now = time.time()
                                rec["ts"].append(now)
                                rec["ns"].append(n)
                                last = n
                                if len(rec["ts"]) == 1:
                                    release()
                                    try:
                                        mi = json.loads(raw[5:])["meta_info"]
                                        rec["cached"] = mi.get("cached_tokens")
                                        rec["prompt_tokens"] = mi.get("prompt_tokens")
                                    except Exception:  # noqa: BLE001
                                        pass
                except Exception as ex:  # noqa: BLE001
                    rec["err"] = "decode " + repr(ex)[:200]
                rec["n_out"] = last

            try:
                await asyncio.gather(pre(), dec())
            finally:
                release()
            return rec

        if a.mode == "warm":
            sem = asyncio.Semaphore(a.warmc * len(pf))
            recs = []
            t0 = time.time()

            async def w(k):
                async with sem:
                    recs.append(await pd(k, k % a.ranks, 1, dict(phase="warm")))

            await asyncio.gather(*[w(k) for k in range(len(lens))])
            dt = time.time() - t0
            bad = [
                dict(k=x["k"], err=x["err"], st=x.get("status"), pf=x.get("pf_status"))
                for x in recs
                if x["err"] or x.get("status") != 200
            ][:5]
            print(
                "RESULT "
                + json.dumps(
                    dict(
                        tag=a.tag,
                        mode="warm",
                        prompts=len(lens),
                        tokens=off[-1],
                        seconds=dt,
                        tok_s=off[-1] / dt,
                        ok=len(recs) - len(bad),
                        bad=bad,
                    )
                )
            )
            return
        # ---- wave: draw, place, check the pools
        want = [int(x) for x in a.counts.split(",")] if a.counts else [a.b] * a.ranks
        assert len(want) == a.ranks, "--counts needs one number per rank"
        N = sum(want)
        rng = random.Random(a.draw)
        plan = None
        for attempt in range(a.tries):
            pick = rng.sample(range(len(lens)), N)
            m = st.mean(lens[k] for k in pick)
            if abs(m / a.target - 1) > a.tol:
                continue
            load = [0] * a.ranks
            cnt = [0] * a.ranks
            asg = {}
            for k in sorted(pick, key=lambda k: -lens[k]):
                r = min(
                    (i for i in range(a.ranks) if cnt[i] < want[i]),
                    key=lambda i: load[i] / max(1, want[i]),
                )
                asg[k] = r
                load[r] += lens[k] + a.reserve
                cnt[r] += 1
            if max(load) <= a.pool:
                plan = (pick, asg, load, m, attempt)
                break
        if plan is None:
            print(
                "RESULT "
                + json.dumps(
                    dict(
                        tag=a.tag,
                        mode="wave",
                        ranks=a.ranks,
                        b=a.b,
                        counts=want,
                        fits=False,
                        tries=a.tries,
                        target=a.target,
                        pool=a.pool,
                    )
                )
            )
            return
        pick, asg, load, m, attempt = plan
        samples = []
        stop = [False]

        async def poll():
            while not stop[0]:
                try:
                    async with s.get(
                        a.decode + "/v1/loads?include=core", headers=hdr
                    ) as r:
                        lo = json.loads(await r.read()).get("loads") or []
                        samples.append(
                            dict(
                                t=time.time(),
                                run=[x.get("num_running_reqs") for x in lo],
                                wait=[x.get("num_waiting_reqs") for x in lo],
                                used=[x.get("num_used_tokens") for x in lo],
                                cap=[x.get("max_total_num_tokens") for x in lo],
                            )
                        )
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(2.0)

        pt = asyncio.ensure_future(poll())
        res = await asyncio.gather(
            *[pd(k, asg[k], a.out_len, dict(phase="wave")) for k in pick]
        )
        stop[0] = True
        await pt
    ok = [
        x for x in res if not x["err"] and x.get("status") == 200 and len(x["ts"]) > 2
    ]
    w0 = max(x["ts"][0] for x in ok) if ok else 0
    w1 = min(x["ts"][-1] for x in ok) if ok else 0
    tp = []
    toks = 0
    for x in ok:
        iw = [(t, n) for t, n in zip(x["ts"], x["ns"]) if w0 <= t <= w1]
        if len(iw) > 1 and iw[-1][1] > iw[0][1]:
            tp.append((iw[-1][0] - iw[0][0]) / (iw[-1][1] - iw[0][1]) * 1000.0)
            toks += iw[-1][1] - iw[0][1]
    win = max(0.0, w1 - w0)
    sw = [x for x in samples if w0 <= x["t"] <= w1 and x["used"] and x["cap"]]
    kv = [[u / c for u, c in zip(x["used"], x["cap"])] for x in sw]
    out = dict(
        tag=a.tag,
        mode="wave",
        ranks=a.ranks,
        b=(a.b if not a.counts else None),
        counts=want,
        b_mean=N / a.ranks,
        b_max=max(want),
        n=N,
        fits=True,
        pf_conc=a.pf_conc,
        draw=a.draw,
        attempt=attempt,
        ctx_mean=m,
        ctx_max=max(lens[k] for k in pick),
        target=a.target,
        out_len=a.out_len,
        planned_rank_load_max=max(load) / a.pool,
        planned_rank_load_mean=st.mean(load) / a.pool,
        n_ok=len(ok),
        n_err=N - len(ok),
        window_s=win,
        tpot_p50=pct(tp, 50),
        tpot_p90=pct(tp, 90),
        tpot_mean=(st.mean(tp) if tp else None),
        tok_s=(toks / win if win > 0 else None),
        tok_s_per_gpu=(toks / win / a.ranks if win > 0 else None),
        fill_s=(w0 - min(x["t_send"] for x in ok) if ok else None),
        cached_share=(
            sum(x.get("cached") or 0 for x in ok)
            / max(1, sum(x.get("prompt_tokens") or 0 for x in ok))
            if ok
            else None
        ),
        running_min=(min(sum(x["run"]) for x in sw) if sw else None),
        waiting_max=(max(sum(x["wait"]) for x in sw) if sw else None),
        kv_rank_mean=(st.mean(st.mean(v) for v in kv) if kv else None),
        kv_rank_max=(max(max(v) for v in kv) if kv else None),
        kv_fullest_mean=(st.mean(max(v) for v in kv) if kv else None),
        errs=[x["err"] for x in res if x["err"]][:3],
    )
    os.makedirs(a.outdir, exist_ok=True)
    rr = []
    for x in res:
        y = {kk: v for kk, v in x.items() if kk not in ("ts", "ns")}
        y["t_first"] = x["ts"][0] if x["ts"] else None
        y["t_last"] = x["ts"][-1] if x["ts"] else None
        rr.append(y)
    json.dump(
        dict(
            result=out,
            plan=[dict(k=k, rank=asg[k], length=lens[k]) for k in pick],
            samples=samples,
            records=rr,
        ),
        open(os.path.join(a.outdir, a.tag + ".dsa.json"), "w"),
    )
    print("RESULT " + json.dumps(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["warm", "wave"], default="wave")
    p.add_argument(
        "--set", required=True, help="JSON list of context lengths, or a,b,c"
    )
    p.add_argument("--prompts", required=True)
    p.add_argument("--ranks", type=int, required=True)
    p.add_argument("--b", type=int, default=1)
    p.add_argument(
        "--target", type=float, default=None, help="mean context of a wave (wave mode)"
    )
    p.add_argument(
        "--tol",
        type=float,
        default=None,
        help="tolerance of the wave's mean context (wave mode)",
    )
    p.add_argument("--draw", type=int, default=1)
    p.add_argument("--tries", type=int, default=4000)
    p.add_argument(
        "--pool",
        type=int,
        required=True,
        help="KV pool of one decode rank, tokens (boot log)",
    )
    p.add_argument(
        "--reserve",
        type=int,
        required=True,
        help="reserved decode tokens per request (launch line)",
    )
    p.add_argument(
        "--out-len",
        type=int,
        default=None,
        help="output tokens per request (wave mode)",
    )
    p.add_argument("--stream-interval", type=int, default=4)
    p.add_argument("--warmc", type=int, default=2)
    p.add_argument(
        "--counts", default="", help="uneven wave: requests per rank, comma separated"
    )
    p.add_argument("--pf-conc", type=int, default=3)
    p.add_argument("--prefill", required=True)
    p.add_argument("--boot-host", required=True)
    p.add_argument("--boot-port", required=True)
    p.add_argument("--decode", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--read-timeout", type=float, default=1800.0)
    p.add_argument("--tag", default="dsa")
    p.add_argument("--outdir", default=".")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.mode == "wave" and (a.target is None or a.tol is None or a.out_len is None):
        p.error("wave mode needs --target, --tol and --out-len")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
