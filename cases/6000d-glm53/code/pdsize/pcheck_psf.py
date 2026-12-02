#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: self-check of the replay's prefill-engine model against the full-stack prefill single stress it was built from.
# Replace for your environment: it follows your own prefill model and stress client.
"""Self-check of the replay's prefill engine (replay_agentx.PEngine) against the FULL-STACK prefill single stress it was
built from (site/scripts/psf_levels.sh, table from ptable_psf.py). The stress's own closed loop is replayed: CONC requests in flight
per engine, the workers of an engine walk its entries of the request set in turn (entry i belongs to engine i % ENGINES; the
entries of an engine in the client's shuffled order, --seed = the client's, recorded in the RESULT lines); a request enters the engine, is computed in rounds under the engine's schedule policy, has its first token one hand-over time
after its last round, and only then the worker sends its next request.
Unlike the standalone check (pcheck.py) the throughput does not agree by construction here: the table gives tokens/s by
requests INSIDE the engine, the loop holds requests IN FLIGHT, and the hand-over time decides how many of those are inside.
So requests/s, tokens/s and the latency distribution of every level are all checks. Nothing is fitted.
usage: pcheck_psf.py TABLE.json SET.json --engines 2 --max-running 32 --chunk 4096 --policy shortest-prefill-first
       --aging 0.05 --batch 8 --duration 60 --skip 15 --seed 20261127"""

import argparse, heapq, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_agentx as RA

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("set")
ap.add_argument("--engines", type=int, required=True)
ap.add_argument("--max-running", type=int, required=True)
ap.add_argument("--chunk", type=int, required=True)
ap.add_argument("--policy", required=True, choices=["fcfs", "shortest-prefill-first"])
ap.add_argument("--aging", type=float)
ap.add_argument("--batch", type=int)
ap.add_argument("--duration", type=float, required=True)
ap.add_argument("--skip", type=float, required=True)
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
T = json.load(open(a.table))
S = json.load(open(a.set))
rule = {"fcfs": "fcfs", "shortest-prefill-first": "spf"}[a.policy]
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
print(
    "in flight | req/s model / measured | uncached tok/s by the engine (forwards in the window) model / measured | by the client (requests ending in the window) model / measured | first token mean, p50, p90, p99: model / measured | inside model / measured"
)
for pt in sorted(T["points"], key=lambda p: p["in_flight"]):
    conc = pt["in_flight"]
    tot = dict(n=0, tok=0, lat=[], ins=0.0, busy=0.0, work=0)
    for e in range(a.engines):
        m = [i for i in range(len(S)) if i % a.engines == e]
        random.Random(a.seed + e).shuffle(m)  # as code/stress/pstress_pd.py
        eng = RA.PEngine(
            T["levels"],
            a.max_running,
            a.chunk,
            rule,
            a.aging,
            a.batch,
            T.get("handover_levels"),
        )
        pos = [k * len(m) // conc for k in range(conc)]
        heap = [(0.0, k) for k in range(conc)]
        t = 0.0
        while t < a.duration:
            while heap and heap[0][0] <= t:
                t0, k = heapq.heappop(heap)
                eng.add((k, t0), S[m[pos[k]]][1], 1)
            d = eng.start_round()
            if d is None:
                if not heap:
                    break
                t = heap[0][0]
                continue
            if t >= a.skip:
                tot["ins"] += eng.inside * d
                tot["busy"] += d
                tot["work"] += sum(eng.blocks)
            t += d
            h = eng.handover()
            for k, t0 in eng.end_round():
                tf = t + h
                if a.skip <= tf <= a.duration:
                    tot["lat"].append(tf - t0)
                    tot["tok"] += S[m[pos[k]]][1]
                    tot["n"] += 1
                pos[k] = (pos[k] + 1) % len(m)
                heapq.heappush(heap, (tf, k))
    lat = sorted(tot["lat"])
    w = (a.duration - a.skip) * a.engines
    print(
        "%9d | %5.2f / %5.2f | %6.0f / %6.0f | %6.0f / %6.0f | %.2f %.2f %.2f %.2f / %.2f %.2f %.2f %.2f | %.1f / %.1f"
        % (
            conc,
            tot["n"] / w,
            pt["rate_per_engine"],
            tot["work"] / w,
            pt["uncached_tok_s_per_engine"],
            tot["tok"] / w,
            pt["client_uncached_tok_s_per_engine"],
            sum(lat) / max(1, len(lat)),
            q(lat, 0.5),
            q(lat, 0.9),
            q(lat, 0.99),
            pt["ttft_mean"],
            pt["ttft_p50"],
            pt["ttft_p90"],
            pt["ttft_p99"],
            tot["ins"] / max(1e-9, tot["busy"]),
            pt["inside"],
        )
    )
