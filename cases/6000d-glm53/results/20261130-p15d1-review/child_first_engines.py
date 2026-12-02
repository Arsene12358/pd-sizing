#!/usr/bin/env python3
"""p15d1 复盘（kvcache 的 C7 请求）：回放里“子会话第一个请求且 S >= 2,048”的命中率随 P 台数怎么变。
p15d1 登记的输入（每步 x1.05），P 取 3 / 4 / 6 台，路数按台数从 1,712 等比缩；SAME_ENGINE 开（登记）和关（任何 P 上都当作有提供者的状态）；另加关掉共享存储的两组；再加 LANE_ROUTE（一路的所有流都去同一台 P，子会话跟着父会话）的两组。
单进程。用法（在新栈 case 目录）：python3 child_first_engines.py OUT.json"""

import collections, json, os, sys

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
    curve_scale=1.05,
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN[k]
    )
KEEP = {}
_run = sizing.run
SE = {"v": None}


def run(job, keep=False):
    if SE["v"] is not None:
        RA.SAME_ENGINE = SE["v"]
    s, res = _run(job, keep=True)
    KEEP["res"] = res
    return (s, res)


sizing.run = run
out = []
CASES = [
    (3, True, True, False),
    (4, True, True, False),
    (6, True, True, False),
    (3, False, True, False),
    (6, False, True, False),
    (3, True, False, False),
    (6, True, False, False),
    (3, True, True, True),
    (6, True, True, True),
]
if len(sys.argv) > 2:
    CASES = [c for c in CASES if c[3]]  # 只跑 LANE_ROUTE 的两组
for kp, se, l3, lr in CASES:
    SE["v"] = se
    lanes = round(1712 * kp / 6 / 8) * 8
    r = pin4.job(
        dict(
            name="x",
            cfg=IN["cfg"],
            kp=kp,
            lanes=lanes,
            over=dict(
                BASE,
                **({} if l3 else {"l3": None}),
                **({"lane_route": True} if lr else {}),
            ),
        )
    )
    res = KEEP["res"]
    t0, t1 = res["T_p"], res["T_p"] + res["wall"]
    cf = [
        x
        for x in res["records"]
        if not x["primer"]
        and t0 <= x["t_start"] < t1
        and x.get("child_first")
        and (x.get("S") or 0) >= 2048
    ]
    hit = [x for x in cf if x["isl"] - x["miss"] > 0]
    why = collections.Counter(x.get("ck") for x in cf if x["isl"] - x["miss"] == 0)
    n = sum(1 for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1)
    row = dict(
        kp=kp,
        lanes=lanes,
        same_engine=se,
        store=l3,
        lane_route=lr,
        uncached=round(r["uncached"]),
        per_gpu=round(r["per_gpu"], 1),
        child_first_n=len(cf),
        hit_share=round(len(hit) / len(cf), 3),
        miss_tokens_per_request=round(
            sum(x["miss"] for x in cf if x["isl"] - x["miss"] == 0) / n
        ),
        why={str(k): v for k, v in why.items()},
        hit_via_store=sum(1 for x in hit if x.get("l3_tokens") or x.get("l3_ckpt")),
    )
    out.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
