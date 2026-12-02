#!/usr/bin/env python3
"""INTERIM prefill table for the full stack (2026-11-27 07:2x). psb1 stressed ONE STANDALONE PP4 (no decode engine attached);
the same engines inside the full stack (router + DEP16 attached, one output token: single stress pst16 p340, 02:04-02:19)
saturate 10 % lower. Until the level sweep is repeated in the full stack, every level of psb1 is scaled by
  F = saturated new tokens per second per engine in p340 / saturated uncached tokens per second in psb1
(the forwards are equally full in both, about 4,000 new tokens, so F is the ratio of forwards per second: each forward takes
1 / F as long). A closed loop keeps requests in flight = rate x latency, so the first-token times of a level are divided by F.
p340 figures: PP0 "Prefill batch" lines of runs/pst16/prefill86/agx-t-{a,b}.node0.log on 079, 18:04:35-18:19:35 UTC (900 s),
read with code/stress/pfwd.awk: 25,341 and 25,224 new tokens per second, queue 7.6 / 7.5 (saturated).
usage: ptable_pp4_fs340.make.py SRC.json OUT.json"""

import json, sys

P340 = (25341.0, 25224.0)  # new tokens per second of the two engines, 900 s window
src, out = sys.argv[1], sys.argv[2]
t = json.load(open(src))
sat = sum(P340) / len(P340)
f = sat / t["tps_sat"]
t["name"] = (
    "INTERIM: psb1 levels x %.4f = saturated token throughput in the full stack (pst16 p340: %.0f per PP4) / standalone (psb1: %.0f)"
    % (f, sat, t["tps_sat"])
)
t["derived"] = dict(
    source=src,
    factor=f,
    full_stack_tps_sat=sat,
    full_stack_engines=list(P340),
    note="levels below saturation are scaled, not measured in the full stack",
)
t["tps_sat"] = sat
t["levels"] = [[c, v * f] for c, v in t["levels"]]
for p in t["points"]:
    for k in ("uncached_tok_s_per_engine", "rate_per_engine"):
        p[k] *= f
    for k in ("ttft_mean", "ttft_p50", "ttft_p90", "ttft_p99"):
        p[k] /= f
    p["q"] = [x / f for x in p["q"]]
json.dump(t, open(out, "w"))
print(
    "factor %.4f tps_sat %.0f levels %s"
    % (f, sat, [(c, round(v)) for c, v in t["levels"]])
)
