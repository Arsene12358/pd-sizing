#!/usr/bin/env python3
# E3 lane scan: same inputs as r10_p15s_on_1712.json (p15d's settings), lanes below the night's pick, to find where the prefill load is <= 0.85.
# Two versions per count: method (single-stress inputs + engine order) and expected (decode step x1.05).
# usage (from the tester's newstack case dir, PIN4_RA_DIR=<pin4>/dly): python3 scan.py IN.json OUT.json LO HI STEP
import fcntl, json, multiprocessing as mp, os, sys

P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

IN = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
lo, hi, st = map(int, sys.argv[3:6])
D = IN["decode"]
BASE = dict(
    acc=IN["acc"],
    ranks=D["ranks"],
    gpus=D["gpus"],
    pool=D["pool"],
    max_running_per_card=D["cap"],
    curve=sorted(tuple(x) for x in D["curve"]),
    alpha=D["alpha"],
    l3=IN.get("l3"),
    reserve=D["reserve"],
)
for k in ("table", "gate", "dataset", "cold_t", "l3_delay_tokens"):
    if IN.get(k) is not None:
        BASE[k] = IN[k]
specs = [
    dict(name=v, cfg=IN["cfg"], kp=IN["kp"], lanes=L, over=dict(BASE, **ov))
    for L in range(lo, hi + 1, st)
    for v, ov in (("method", {}), ("step x1.05", dict(curve_scale=1.05)))
]
lock = open(sizing.LOCK, "w")
fcntl.flock(lock, fcntl.LOCK_EX)
res = (
    mp.get_context("fork").Pool(4, maxtasksperchild=1).map(pin4.job, specs, chunksize=1)
)
keys = (
    "per_gpu",
    "tpot_p50",
    "tpot_p90",
    "ttft_p50",
    "ttft_p90",
    "ttft_mean",
    "done_rate",
    "per_card",
    "p_util",
    "uncached",
    "hit",
    "out_tok_s",
    "osl",
    "isl",
)
rows = [
    dict(
        name=s["name"],
        lanes=s["lanes"],
        **{k: r.get(k) for k in keys},
        blocks_ttft_p90=[round(b["ttft_p90"], 1) for b in r.get("blocks") or []],
    )
    for s, r in zip(specs, res)
]
json.dump(rows, open(OUT, "w"), indent=1)
for x in rows:
    print(
        "%-11s %5d lanes: %6.1f /GPU, %5.2f req/s, TPOT p50 %5.2f, ft p50 %5.2f p90 %5.2f, decoding/card %5.2f, P load %.3f, uncached %5.0f, hit %.4f"
        % (
            x["name"],
            x["lanes"],
            x["per_gpu"],
            x["done_rate"],
            x["tpot_p50"],
            x["ttft_p50"],
            x["ttft_p90"],
            x["per_card"],
            x["p_util"],
            x["uncached"],
            x["hit"],
        )
    )
