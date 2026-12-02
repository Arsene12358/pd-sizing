#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: draws the request set of the prefill single stress ([cached prefix, uncached tail] pairs) from the stage-1 replay.
# Replace for your environment: the 256-token resume grid (this model's cache); the set format if your stress client differs.
"""Request set for the prefill single stress (code/stress/pstress_set.py), drawn from the dataset replay.
The replay (ideal prefill, TPOT = target, the lane count of the stage-1 level next to the TPOT target) gives every request the
client sends in the window with its prompt length and the tokens the prefill engine has to compute for it (uncached). The set
= K of these requests taken at equal steps of the uncached-token ranking (so small increments, larger ones and cold prompts
appear in their real proportion), each written as [prefix, tail]: prefix = cached tokens, cut down to the 256-token grid the
engine resumes on; tail = the rest of the prompt (what is computed). A cold request is [0, prompt length].
K = the largest number whose prefixes fit --prefix-budget tokens (what the prefill engine keeps on the GPU beside one level's
new tokens: its KV pool from the boot log minus duration x token throughput).
usage: pset.py CONFIG.json OUT.json --prefix-budget TOKENS [--lanes N]"""

import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sizing as SZ

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("out")
ap.add_argument("--prefix-budget", type=int, required=True)
ap.add_argument("--lanes", type=int)
a = ap.parse_args()
SZ._init(a.config)
cfg = SZ.CFG
target = cfg["sla"]["tpot_ms"]
if a.lanes is None:
    st1 = json.load(open(os.path.join(cfg["out"], "stage1.json")))
    b, _ = SZ.curve_inv(cfg["decode"]["curve"], target)
    lv = st1["levels"]
    if st1.get("key") != SZ.stage1_key(cfg):
        raise SystemExit(
            "stage1.json in %s was made with other inputs: run `sizing.py CONFIG stage1` first"
            % cfg["out"]
        )
    a.lanes = lv[str(min(max(1, round(b)), max(int(k) for k in lv)))]["lanes"]
s, res = SZ.run((a.lanes, "ideal", target), keep=True)
t0 = res["T_p"]
t1 = t0 + res["wall"]
req = sorted(
    (x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1),
    key=lambda x: (x["miss"], x["isl"], x["id"]),
)
n = len(req)


def pick(k):
    out = []
    for i in range(k):
        x = req[int((i + 0.5) * n / k)]
        pre = (x["isl"] - x["miss"]) // 256 * 256
        out.append([pre, x["isl"] - pre])
    return out


K = next(
    k
    for k in range(min(n, 4096), 0, -1)
    if sum(p for p, _ in pick(k)) <= a.prefix_budget
)
S = pick(K)
json.dump(S, open(a.out, "w"))
json.dump(
    dict(
        made_by="code/pdsize/pset.py",
        argv=sys.argv[1:],
        config=cfg["ident"]["config"],
        lanes=a.lanes,
        tpot_ms=target,
        prefix_budget=a.prefix_budget,
        requests=K,
        replay_requests=n,
        replay_uncached_mean=sum(x["miss"] for x in req) / n,
        set_uncached_mean=sum(t for _, t in S) / K,
        dataset_md5=cfg["ident"]["dataset_md5"],
        code_md5=cfg["ident"]["code_md5"],
        client=cfg["client"],
    ),
    open(a.out + ".meta.json", "w"),
    indent=1,
)  # how this set was made (the set itself stays a bare list for the stress client)
print(
    "replay at %d lanes: %d requests, uncached per request %.0f (median %d), cold %.1f %%, prompt mean %.0f"
    % (
        a.lanes,
        n,
        sum(x["miss"] for x in req) / n,
        req[n // 2]["miss"],
        100.0 * sum(1 for x in req if x["miss"] >= x["isl"]) / n,
        sum(x["isl"] for x in req) / n,
    )
)
print(
    "set: %d requests, prefixes %d tokens in all (budget %d), tail mean %.0f (median %d), cold %d, longest prefix %d, longest tail %d -> %s"
    % (
        K,
        sum(p for p, _ in S),
        a.prefix_budget,
        sum(t for _, t in S) / K,
        sorted(t for _, t in S)[K // 2],
        sum(1 for p, _ in S if p == 0),
        max(p for p, _ in S),
        max(t for _, t in S),
        a.out,
    )
)
