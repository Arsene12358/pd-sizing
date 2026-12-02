#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: self-check of the replay's prefill-engine model against the standalone prefill single stress it was built from.
# Replace for your environment: it follows your own prefill model and stress client.
"""Self-check of the replay's prefill engine (replay_agentx.PEngine) against the prefill single stress it was built from:
the request set of the stress is fed to the engine in the stress's own closed loop (CONC requests inside, the workers walk the
set in turn from evenly spread starts) and the latency distribution of every level is compared with the measured one.
The throughput agrees by construction (tps(c) IS the measured throughput); what is checked is the latency of single requests
(the round rule), i.e. what the sizing later reads as first-token time. Nothing is fitted here or anywhere else.
usage: pcheck.py TABLE.json SET.json --max-running 32 --chunk 4096 --duration 60 --skip 10"""

import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_agentx as RA

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("set")
ap.add_argument("--max-running", type=int, required=True)
ap.add_argument("--chunk", type=int, required=True)
ap.add_argument("--duration", type=float, required=True)
ap.add_argument("--skip", type=float, required=True)
ap.add_argument("--rule", default="fcfs", choices=["fcfs", "each"])
a = ap.parse_args()
T = json.load(open(a.table))
S = json.load(open(a.set))
K = len(S)
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
print(
    "level | req/s model / measured | uncached tok/s model / measured | latency mean, p50, p90, p99: model / measured"
)
for pt in sorted(T["points"], key=lambda p: p["in_flight"]):
    conc = pt["in_flight"]
    eng = RA.PEngine(T["levels"], a.max_running, a.chunk, a.rule)
    t = 0.0
    pos = [k * K // conc for k in range(conc)]
    lat = []
    tok = 0
    n = 0
    for k in range(conc):
        eng.add((k, 0, 0.0), S[pos[k]][1])
    while t < a.duration:
        t += eng.start_round()
        for k, j, t0 in eng.end_round():
            if a.skip <= t <= a.duration:
                lat.append(t - t0)
                tok += S[pos[k]][1]
                n += 1
            pos[k] = (pos[k] + 1) % K
            eng.add((k, j + 1, t), S[pos[k]][1])
    lat.sort()
    w = a.duration - a.skip
    print(
        "%5d | %5.2f / %5.2f | %6.0f / %6.0f | %.2f %.2f %.2f %.2f / %.2f %.2f %.2f %.2f"
        % (
            conc,
            n / w,
            pt["rate_per_engine"],
            tok / w,
            pt["uncached_tok_s_per_engine"],
            sum(lat) / len(lat),
            q(lat, 0.5),
            q(lat, 0.9),
            q(lat, 0.99),
            pt["ttft_mean"],
            pt["ttft_p50"],
            pt["ttft_p90"],
            pt["ttft_p99"],
        )
    )
