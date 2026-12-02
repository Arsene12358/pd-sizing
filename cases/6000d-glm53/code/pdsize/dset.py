#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: draws the contexts and the even / uneven batches of the decode single stress from stage 1.
# Replace for your environment: the batch layout (requests per decode rank of a DEP engine) and the KV fit rule.
"""Inputs of the decode single stress (code/stress/dstress_agx.py through site/scripts/dsa5_master.sh) from stage 1 of the sizing.
  * context set: N contexts of requests in decode, drawn in stage 1 in proportion to output length (the highest level's draw,
    which covers the most lanes); N = cards x the highest level to be stressed (the largest batch needs that many prompts)
  * target: the mean context in decode (stage 1, "ctx_in_decode") of each level to be stressed; a batch is drawn from the set
    until its mean is within the SLA tolerance of the target (the deck's rule, slide 34)
  * uneven batches: at each level in --uneven, x = 1, 2, 4, ... requests are moved from x other cards to ONE card (the total
    stays b x cards, the busiest card holds b + x), as long as b + x stays within the cards' running cap
usage: dset.py CONFIG.json OUT.json --levels 18,20 --uneven 6,18"""

import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sizing as SZ

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("out")
ap.add_argument("--levels", required=True)
ap.add_argument("--uneven", default="")
a = ap.parse_args()
cfg = SZ.load(a.config)
d = cfg["decode"]
st1 = json.load(open(os.path.join(cfg["out"], "stage1.json")))
if st1.get("key") != SZ.stage1_key(cfg):
    raise SystemExit(
        "stage1.json in %s was made with other inputs: run `sizing.py CONFIG stage1` first"
        % cfg["out"]
    )
st = st1["levels"]
lv = [int(x) for x in a.levels.split(",")]
un = [int(x) for x in a.uneven.split(",") if x]
top = str(max(int(k) for k in st))
n = d["ranks"] * max(lv + un)
pool = st[top]["contexts"]
assert len(pool) >= n, "stage 1 holds %d contexts at level %s, %d needed" % (
    len(pool),
    top,
    n,
)
cap = d["max_running_per_card"]
tol = cfg["sla"]["tolerance"]
seed = cfg["client"]["seed"]
M = {b: st[str(b)]["ctx_in_decode"] for b in sorted(set(lv + un))}
for b in sorted(M):
    print(
        "level %2d: mean context in decode %.0f (a batch may be %.0f - %.0f)"
        % (b, M[b], M[b] * (1 - tol), M[b] * (1 + tol))
    )
lo = max(M[b] * (1 - tol) for b in M)
hi = min(M[b] * (1 + tol) for b in M)
if lo > hi:
    raise SystemExit(
        "the ranges of these levels do not overlap: run them with their own targets"
    )
target = (lo + hi) / 2
print("one target for all these levels: %.0f (inside every level's range)" % target)
# the largest batch takes the whole set, so the set itself has to meet the target: subsets of the stage-1 draw are tried in turn
# (the deck's rule: select until the mean matches) and the first one inside [lo, hi] is taken
import random

for j in range(100000):
    ctx = random.Random("%s:dset:%d" % (seed, j)).sample(pool, n)
    if lo <= sum(ctx) / n <= hi:
        break
else:
    raise SystemExit("no subset of the stage-1 draw meets the target")
json.dump(ctx, open(a.out, "w"))
print(
    "set: %d contexts (try %d), mean %.0f, max %d, sum %.1fM tokens -> %s"
    % (n, j, sum(ctx) / n, max(ctx), sum(ctx) / 1e6, a.out)
)
pats = []
for b in un:
    x = 1
    while b + x <= cap and x <= d["ranks"] - 1:
        pats.append(
            ",".join(map(str, [b + x] + [b - 1] * x + [b] * (d["ranks"] - 1 - x)))
        )
        x *= 2
print('UNEVEN="%s"' % " ".join(pats))
json.dump(
    dict(
        made_by="code/pdsize/dset.py",
        argv=sys.argv[1:],
        config=cfg["ident"]["config"],
        levels=lv,
        uneven_levels=un,
        target=target,
        band=[lo, hi],
        level_mean_context=M,
        tolerance=tol,
        contexts=n,
        set_mean=sum(ctx) / n,
        set_tokens=sum(ctx),
        subset_try=j,
        uneven=pats,
        stage1_level=top,
        dataset_md5=cfg["ident"]["dataset_md5"],
        code_md5=cfg["ident"]["code_md5"],
        client=cfg["client"],
    ),
    open(a.out + ".meta.json", "w"),
    indent=1,
)  # how this set was made, with the target and the uneven batches the stress is started with
