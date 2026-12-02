#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: the same prefill table from a STANDALONE prefill engine (no decode engine attached; it read 7 % high here).
# Replace for your environment: the log parsing.
"""Prefill table from the fast prefill single stress (site/scripts/psb_levels.sh + pstress_set.py): one RESULT line per concurrency
level in runs/RUN/sweep.log. Output = the format code/pdsize/sizing.py reads (see code/pdsize/ptable.py): tps_sat = the highest
uncached tokens per second of the sweep, confirmed when the level after it gained less than --tol (the sweep's stop rule);
points = the levels up to the saturated one, each with its utilisation (uncached tok/s / tps_sat) and the latency of the
1-token request (= first-token time without the KV hand-over to a decode engine): mean and permille quantiles.
usage: ptable_psb.py SWEEP.log OUT.json --gpus 4 --tol 0.05 --name "PP4 ..." """

import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("out")
ap.add_argument("--gpus", type=int, required=True)
ap.add_argument("--tol", type=float, required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()
L = []
for l in open(a.log):
    if "RESULT {" not in l:
        continue
    j = json.loads(l[l.index("RESULT {") + 7 :])
    if j.get("mode") == "loop" and j.get("lat_q") and not j["n_err"]:
        L.append(j)
L.sort(key=lambda j: j["conc"])
top = max(L, key=lambda j: j["uncached_tok_s"])
sat = top["uncached_tok_s"]
after = [j for j in L if j["conc"] > top["conc"]]
before = [j for j in L if j["conc"] < top["conc"]]
confirmed = bool(after) or (
    bool(before) and sat < (1 + a.tol) * before[-1]["uncached_tok_s"]
)
pts = []
for j in L:
    if j["conc"] > top["conc"]:
        continue
    pts.append(
        dict(
            tag=j["tag"],
            in_flight=j["conc"],
            util=j["uncached_tok_s"] / sat,
            uncached_tok_s_per_engine=j["uncached_tok_s"],
            rate_per_engine=j["req_s"],
            uncached_per_request=j["uncached_mean"],
            ttft_mean=j["lat_mean"],
            ttft_p50=j["lat_q"][500],
            ttft_p90=j["lat_q"][900],
            ttft_p99=j["lat_q"][990],
            records=j["n_in_window"],
            cached_ok_share=j["cached_ok_share"],
            q=j["lat_q"],
        )
    )
for j in L:
    print(
        "in flight %2d: %.2f req/s, %.0f uncached tok/s (%.0f per request), latency mean %.2f s, p50 %.2f, p90 %.2f, p99 %.2f, cached as planned %.0f %%%s"
        % (
            j["conc"],
            j["req_s"],
            j["uncached_tok_s"],
            j["uncached_mean"],
            j["lat_mean"],
            j["lat_q"][500],
            j["lat_q"][900],
            j["lat_q"][990],
            100 * (j["cached_ok_share"] or 0),
            "  <- saturated"
            if j is top
            else (
                "  (past saturation, not in the table)"
                if j["conc"] > top["conc"]
                else ""
            ),
        )
    )
print(
    "token throughput of one engine at saturation: %.0f uncached tok/s (%s)"
    % (
        sat,
        "confirmed by the sweep's stop rule"
        if confirmed
        else "NOT confirmed: the sweep ended while the throughput was still rising, so this is a lower bound",
    )
)
levels = [
    [j["conc"], j["uncached_tok_s"]] for j in L if j["conc"] <= top["conc"]
]  # requests inside the engine -> uncached tokens per second (what the replay's prefill engine runs at)
json.dump(
    dict(
        name=a.name,
        decode_attached=False,
        gpus_per_engine=a.gpus,
        tps_sat=sat,
        saturation_confirmed=confirmed,
        set_uncached_mean=top.get("set_uncached_mean"),
        levels=levels,
        points=pts,
    ),
    open(a.out, "w"),
)
