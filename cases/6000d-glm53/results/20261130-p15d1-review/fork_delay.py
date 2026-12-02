#!/usr/bin/env python3
"""p15d1 复盘（kvcache 7.9 的请求）：回放里子会话第一个请求（S >= 2,048）按流的种类分的命中率，延迟写状态开（N = 2M，登记）和关。
流的种类：fa* = 主对话的分叉，sa* = 子 agent。6 台 P，1,712 路，每步 x1.05，不限速。单进程。
用法（在新栈 case 目录）：python3 fork_delay.py OUT.json"""

import collections, json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(H, "lag")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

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


def run(job, keep=False):
    s, res = _run(job, keep=True)
    KEEP["res"] = res
    return (s, res)


sizing.run = run
out = []
for name, over in (
    ("延迟写开（N = 2M，登记）", {}),
    ("延迟写关", {"l3_delay_tokens": None}),
):
    r = pin4.job(
        dict(name=name, cfg=IN["cfg"], kp=6, lanes=1712, over=dict(BASE, **over))
    )
    res = KEEP["res"]
    t0, t1 = res["T_p"], res["T_p"] + res["wall"]
    prof = [x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1]
    n = len(prof)
    row = dict(
        name=name,
        uncached=round(r["uncached"]),
        per_gpu=round(r["per_gpu"], 1),
        kinds={},
    )
    for kind in ("fa", "sa"):
        cf = [
            x
            for x in prof
            if x.get("child_first")
            and x["stream"].startswith(kind)
            and (x.get("S") or 0) >= 2048
        ]
        hit = [x for x in cf if x["isl"] - x["miss"] > 0]
        bins = collections.defaultdict(lambda: [0, 0])
        for x in cf:
            b = next(
                lab
                for lo, lab in (
                    (131072, "131k+"),
                    (65536, "65-131k"),
                    (32768, "32-65k"),
                    (16384, "16-32k"),
                    (8192, "8-16k"),
                    (0, "2-8k"),
                )
                if x["S"] >= lo
            )
            bins[b][0] += 1
            bins[b][1] += x["isl"] - x["miss"] > 0
        row["kinds"][kind] = dict(
            n=len(cf),
            hit_share=round(len(hit) / max(1, len(cf)), 3),
            miss_tokens_per_request=round(
                sum(x["miss"] for x in cf if x["isl"] - x["miss"] == 0) / n
            ),
            why=dict(
                collections.Counter(
                    str(x.get("ck")) for x in cf if x["isl"] - x["miss"] == 0
                )
            ),
            hit_via_store=sum(1 for x in hit if x.get("l3_tokens") or x.get("l3_ckpt")),
            by_S={
                k: "%d / %.0f %%" % (v[0], 100 * v[1] / v[0])
                for k, v in sorted(bins.items())
            },
        )
    out.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
