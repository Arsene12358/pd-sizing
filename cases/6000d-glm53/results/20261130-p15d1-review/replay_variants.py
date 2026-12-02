#!/usr/bin/env python3
# 单进程跑 p15d1 登记输入（r10_p15s_on_1712.json）的几个变体；每步 x1.05（登记里“预计实测”那一版）。
# 用法（在新栈 case 目录，PIN4_RA_DIR=<pin4>/dly）：python3 one.py OUT.json NAME:KP:LANES:P_SCALE ...
import json, os, sys, time

P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4

IN = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))
D = IN["decode"]
BASE = dict(
    acc=IN["acc"],
    ranks=D["ranks"],
    gpus=D["gpus"],
    pool=D["pool"],
    max_running_per_card=D["cap"],
    curve=sorted(tuple(x) for x in D["curve"]),
    alpha=D["alpha"],
    l3=IN["l3"],
    reserve=D["reserve"],
    curve_scale=1.05,
)
for k in ("table", "gate", "dataset", "cold_t", "l3_delay_tokens"):
    BASE[k] = IN[k]
out = []
for a in sys.argv[2:]:
    nm, kp, L, ps = a.split(":")
    t = time.time()
    r = pin4.job(
        dict(
            name=nm,
            cfg=IN["cfg"],
            kp=int(kp),
            lanes=int(L),
            over=dict(
                BASE,
                p_scale=float(ps),
                **(
                    {"curve_scale": float(os.environ["CS"])}
                    if os.environ.get("CS")
                    else {}
                ),
            ),
        )
    )
    x = {
        k: r.get(k)
        for k in (
            "per_gpu",
            "done_rate",
            "tpot_p50",
            "ttft_p50",
            "ttft_p90",
            "ttft_mean",
            "per_card",
            "p_util",
            "uncached",
            "osl",
            "off_time",
            "latency_mean",
        )
    }
    x.update(
        name=nm,
        kp=int(kp),
        lanes=int(L),
        p_scale=float(ps),
        blocks_ttft_p90=[round(b["ttft_p90"], 1) for b in r.get("blocks") or []],
        seconds=round(time.time() - t),
    )
    out.append(x)
    print(json.dumps(x, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
