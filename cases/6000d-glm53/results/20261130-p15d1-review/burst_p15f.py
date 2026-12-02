#!/usr/bin/env python3
"""e2e 11-30 的请求：fx1 的配置（1,632 路、6 PP4 + DEP16、固定 4.20、每请求现算约 5,720 = P 表 x0.947、每步 x1.05）
用 aiperf --burst-phase-starts（每一路第一个正式请求都在窗口开始时发）时，积压多久清空；和 spread（默认，按记录的间隔起）比。
按 10 分钟块：首 token p50 / p90、每 GPU、每台 P 每秒现算、块开始时 P 积压的现算 token、块内请求在 P 前等了多久。单进程。
用法（在新栈 case 目录）：python3 burst_p15f.py OUT.json"""

import json, os, sys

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
    p_scale=0.947,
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
CASES = (
    ("spread（默认），3,600 s", False, 3600),
    ("burst，3,600 s", True, 3600),
    ("burst，5,400 s", True, 5400),
)
if len(sys.argv) > 2:
    CASES = CASES[1:2]  # 只重跑 burst 3,600 s
for name, burst, wall in CASES:
    r = pin4.job(
        dict(
            name=name,
            cfg=IN["cfg"],
            kp=6,
            lanes=1632,
            over=dict(BASE, burst=burst, wall=wall),
        )
    )
    res = KEEP["res"]
    t0 = res["T_p"]
    recs = [x for x in res["records"] if not x["primer"]]
    for b, blk in enumerate(r["blocks"]):
        lo, hi = t0 + 600 * b, t0 + 600 * (b + 1)
        blk["p_backlog_tokens_at_start"] = sum(
            x["miss"]
            for x in recs
            if x["t_start"] is not None
            and x["t_start"] <= lo
            and (x.get("t_pdone") is None or x["t_pdone"] > lo)
        )
        W = [
            x["t_pdone"] - x["t_start"]
            for x in recs
            if x["t_start"] is not None
            and lo <= x["t_start"] < hi
            and x.get("t_pdone") is not None
        ]
        blk["p_wait_mean_s"] = sum(W) / max(1, len(W))
        blk["p_load"] = blk["p_tok_s"] / (25260.5 * 0.947)
    first10 = [
        x for x in recs if x["t_start"] is not None and t0 <= x["t_start"] < t0 + 1
    ]
    row = dict(
        name=name,
        burst=burst,
        wall=wall,
        per_gpu=round(r["per_gpu"], 1),
        ttft_p50=round(r["ttft_p50"], 2),
        ttft_p90=round(r["ttft_p90"], 2),
        tpot=round(r["tpot_p50"], 2),
        sent_in_first_second=len(first10),
        store_first_eviction_s=r.get("l3_first_eviction"),
        store_first_own_eviction_s=r.get("l3_first_own_eviction"),
        lost_by=r.get("lost_by"),
        new_trees_by_block=[
            sum(
                1
                for x in recs
                if x.get("cold")
                and x["t_start"] is not None
                and t0 + 600 * b <= x["t_start"] < t0 + 600 * (b + 1)
            )
            for b in range(int(wall // 600))
        ],
        blocks=[
            {k: (round(v, 2) if isinstance(v, float) else v) for k, v in blk.items()}
            for blk in r["blocks"]
        ],
    )
    out.append(row)
    print(
        json.dumps({k: v for k, v in row.items() if k != "blocks"}, ensure_ascii=False),
        flush=True,
    )
    for i, blk in enumerate(row["blocks"]):
        print(
            "  块 %d  开始 %5d  现算/请求 %6.0f  首token p50 %6.1f p90 %6.1f  每GPU %6.1f  P %5.3f  P前等 %6.1f s  块首P积压 %6.1f M"
            % (
                i + 1,
                blk["started"],
                blk["uncached"],
                blk["ttft_p50"],
                blk["ttft_p90"],
                blk["per_gpu"],
                blk["p_load"],
                blk["p_wait_mean_s"],
                blk["p_backlog_tokens_at_start"] / 1e6,
            ),
            flush=True,
        )
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
