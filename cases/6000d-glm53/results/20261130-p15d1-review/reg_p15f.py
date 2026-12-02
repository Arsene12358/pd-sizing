#!/usr/bin/env python3
"""前端修好后那次 15 ms 端到端（总控 11-30 批的；p15d 原配置，只改路由器分词和 D 的 --stream-interval 20）的预测，单进程回放。
输入 = p15d1 登记的输入（r10_p15s_on_1712.json：DEP16 + 6 PP4，名额 24，延迟写 N = 2M，tail state，存储 4 x 2.8e12），回放 ./lag/（开关全关 = dly/）。
每请求现算按复盘的预计约 5,720（回放本身是 5,417）：用 P 表 x 5,417 / 5,720 = 0.947 代入（和登记时“现算多 x %”那几行同一个做法）。
用法（在新栈 case 目录）：python3 reg_p15f.py OUT.json SPEC   SPEC = name:lanes:p_scale:curve_scale:seed[:latest]，可以给多个"""

import json, os, sys, time

H = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(H, "lag")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

RA = pin4.RA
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
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN[k]
    )
SW = {}
_run = sizing.run


def run(job, keep=False):
    RA.STORE_LATEST_ONLY = bool(SW.get("latest"))
    RA.CLIENT_LAG = 0.0
    return _run(job, keep=keep)


sizing.run = run
out = []
for a in sys.argv[2:]:
    f = a.split(":")
    name, L, ps, cs, seed = f[0], int(f[1]), float(f[2]), float(f[3]), f[4]
    SW.clear()
    SW["latest"] = len(f) > 5
    spec = dict(
        name=name,
        cfg=IN["cfg"],
        kp=6,
        lanes=L,
        over=dict(BASE, p_scale=ps, curve_scale=cs),
    )
    if seed != "-":
        spec["seed"] = int(seed)
    t = time.time()
    r = pin4.job(spec)
    x = dict(
        name=name,
        lanes=L,
        p_scale=ps,
        curve_scale=cs,
        seed=seed,
        latest=SW["latest"],
        **{
            k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))
            for k in (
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
                "osl",
                "out_tok_s",
            )
        },
        blocks_ttft_p90=[round(b["ttft_p90"], 1) for b in r.get("blocks") or []],
        store_first_own_eviction_s=r.get("l3_first_own_eviction"),
        seconds=round(time.time() - t),
    )
    out.append(x)
    print(json.dumps(x, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
