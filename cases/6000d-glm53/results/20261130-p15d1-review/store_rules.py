#!/usr/bin/env python3
"""p15d1 复盘（kvcache README 8.2 的请求）：延迟写状态下“存储里只有最新一轮的状态”这条规则，和三种做法。
p15d1 登记的输入（6 台 P，1,712 路，每步 x1.05），回放用 ./lag/（开关全关时和 dly/ 逐位一样）。单进程。
用法（在新栈 case 目录）：python3 store_rules.py OUT.json"""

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
SW = {}


def run(job, keep=False):
    for k in ("STORE_LATEST_ONLY", "FORK_ROUTE", "NO_DELAY_MAIN", "WRITE_ON_FREE"):
        setattr(RA, k, bool(SW.get(k)))
    RA.CLIENT_LAG = float(SW.get("LAG", 0))
    RA.L3_STATS["bytes"] = 0.0
    s, res = _run(job, keep=True)
    KEEP["res"] = res
    return (s, res)


sizing.run = run
CASES = [
    ("登记（规则同 dly/）", {}),
    ("存储只有最新一轮（STORE_LATEST_ONLY）", dict(STORE_LATEST_ONLY=1)),
    ("同上，客户端晚 40 s（像 p15d1）", dict(STORE_LATEST_ONLY=1, LAG=40)),
    ("做法 1：主对话分叉跟主对话走", dict(STORE_LATEST_ONLY=1, FORK_ROUTE=1)),
    ("做法 2：main 流状态不延迟", dict(STORE_LATEST_ONLY=1, NO_DELAY_MAIN=1)),
    ("做法 3：释放前补写", dict(STORE_LATEST_ONLY=1, WRITE_ON_FREE=1)),
]
out = []
for name, sw in CASES:
    SW.clear()
    SW.update(sw)
    r = pin4.job(dict(name=name, cfg=IN["cfg"], kp=6, lanes=1712, over=BASE))
    res = KEEP["res"]
    t0, t1 = res["T_p"], res["T_p"] + res["wall"]
    prof = [x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1]
    row = dict(
        name=name,
        switches=sw,
        uncached=round(r["uncached"], 1),
        per_gpu=round(r["per_gpu"], 1),
        ttft_p90=round(r["ttft_p90"], 2),
        p_util=round(r["p_util"], 3),
        tpot=round(r["tpot_p50"], 2),
        store_bytes_whole_run_TB=round(RA.L3_STATS["bytes"] / 1e12, 3),
        store_first_eviction_s=r.get("l3_first_eviction"),
        store_first_own_eviction_s=r.get("l3_first_own_eviction"),
    )
    for kind in ("fa", "sa"):
        cf = [
            x
            for x in prof
            if x.get("child_first")
            and x["stream"].startswith(kind)
            and (x.get("S") or 0) >= 2048
        ]
        row[kind + "_child_first"] = "%d 个，命中 %.1f %%" % (
            len(cf),
            100 * sum(1 for x in cf if x["isl"] - x["miss"] > 0) / max(1, len(cf)),
        )
    out.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
