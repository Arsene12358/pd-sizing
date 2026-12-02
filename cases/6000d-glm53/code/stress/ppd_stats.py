#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: first-token time by request size from the records of the full-stack prefill stress.
# Replace for your environment: the record format of your own client.
"""Reads the record files of the full-stack prefill stress (pstress_pd.py: OUTDIR/TAG.ppd.json) and prints, per level, the
first-token time by size of the request: by new tokens (what the prefill engine computes) and, for the small requests, by
context length (what is handed over to the decode engine). "after prefill" = decode answer - prefill engine's answer.
usage: ppd_stats.py FILE.ppd.json [...]"""

import json, sys

TB = (512, 2048, 8192, 32768, 10**9)
CB = (32768, 100000, 200000, 400000, 10**9)


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


for f in sys.argv[1:]:
    j = json.load(open(f))
    r = j["result"]
    R = [x for x in j["records"] if x.get("phase") == "loop" and x.get("ok")]
    if not R:
        print(f, "no loop records")
        continue
    t0 = min(x["t0"] for x in R) + r["skip"]
    R = [x for x in R if x["t1"] >= t0]
    print(
        "%s: in flight %d per engine, %d requests, %.0f uncached tok/s per engine (engine counter %s)"
        % (
            r["tag"],
            r["conc"],
            len(R),
            r["uncached_tok_s"],
            r.get("engine_uncached_tok_s"),
        )
    )
    lo = 0
    for hi in TB:
        S = [x for x in R if lo <= x["tail"] < hi]
        lo = hi
        if not S:
            continue
        lat = [x["t1"] - x["t0"] for x in S]
        pf = [x["t_pf"] - x["t0"] for x in S if x.get("t_pf")]
        ho = [x["t1"] - x["t_pf"] for x in S if x.get("t_pf")]
        print(
            "  new tokens < %-10d n %4d  first token p10 %.2f p50 %.2f p90 %.2f s  prefill answer p50 %.2f  after prefill p50 %.2f p90 %.2f  context mean %.0f"
            % (
                hi,
                len(S),
                q(lat, 0.1),
                q(lat, 0.5),
                q(lat, 0.9),
                q(pf, 0.5),
                q(ho, 0.5),
                q(ho, 0.9),
                sum(x["pre"] + x["tail"] for x in S) / len(S),
            )
        )
    lo = 0
    for hi in CB:
        S = [x for x in R if x["tail"] < TB[1] and lo <= x["pre"] + x["tail"] < hi]
        lo = hi
        if not S:
            continue
        lat = [x["t1"] - x["t0"] for x in S]
        ho = [x["t1"] - x["t_pf"] for x in S if x.get("t_pf")]
        print(
            "  new tokens < %d, context < %-10d n %4d  first token p10 %.2f p50 %.2f p90 %.2f s  after prefill p50 %.2f"
            % (TB[1], hi, len(S), q(lat, 0.1), q(lat, 0.5), q(lat, 0.9), q(ho, 0.5))
        )
