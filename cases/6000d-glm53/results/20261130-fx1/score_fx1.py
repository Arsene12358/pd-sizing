#!/usr/bin/env python3
"""fx1 对账：登记的预测（../20261130-p15d1-review/predictions_p15_frontfix.json）对实测，逐项列差，并标出哪个输入要回代。
实测写成 measured_fx1.json（字段见 FIELDS；从 e2e 的 aiperf 汇总、引擎负载采样、逐请求记录里取，每个字段注明出处）。
用法：python3 score_fx1.py measured_fx1.json"""

import json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
P = json.load(
    open(os.path.join(H, "../20261130-p15d1-review/predictions_p15_frontfix.json"))
)
M = json.load(open(sys.argv[1]))
pe = P["predicted_extra"]
FIELDS = [  # (字段, 名字, 预测值, 允许偏差, 偏了说明哪个输入)
    (
        "per_gpu",
        "每 GPU 吞吐",
        P["predicted"]["per_gpu"],
        0.10,
        "请求速率 × 每请求输出：先看下面两行",
    ),
    (
        "tpot_p50",
        "TPOT p50，ms",
        P["predicted"]["tpot_ms"],
        0.10,
        "D 每步（曲线 × 1.05）、每卡解码数、接受长度",
    ),
    (
        "ttft_p90",
        "首 token p90，s",
        P["predicted"]["ttft_s"],
        0.30,
        "P 负载和 P 前排队；第八轮回放的 p90 一向偏高",
    ),
    ("ttft_p50", "首 token p50，s", pe["ttft_p50_s"], 0.30, "同上"),
    (
        "request_rate",
        "请求速率，每秒",
        pe["request_rate"],
        None,
        "闭环：路数 ÷ 一个来回；首 token 和解码时间",
    ),
    (
        "output_per_request",
        "每请求输出 token",
        pe["output_per_request"],
        None,
        "种子 / 起点的抽样",
    ),
    (
        "uncached",
        "每请求现算 token",
        pe["uncached_per_request_equivalent"],
        None,
        "现算假设 5,720（P 表 ×0.947）：回代实测值",
    ),
    (
        "p_load",
        "P 负载（÷ 单压饱和 25,260）",
        pe["prefill_load"],
        None,
        "现算量 × 速率；P 的端到端系数",
    ),
    (
        "prefill_tok_s_per_engine",
        "每台 P 每秒现算",
        pe["prefill_load"] * 25260.5,
        None,
        "同上",
    ),
    (
        "decoding_per_card",
        "每卡在解码",
        pe["decoding_per_card"],
        None,
        "速率 × 解码时长 ÷ 16",
    ),
    (
        "step_ms_mean",
        "D 每步，ms（引擎日志）",
        None,
        None,
        "和“曲线 + 不齐系数 × 多出的条数”×1.05 比（复盘 ① 的算法）",
    ),
]
print("%-26s %10s %10s %8s  %s" % ("项", "预测", "实测", "差", "偏了先查"))
for k, nm, pv, tol, why in FIELDS:
    mv = M.get(k)
    if mv is None:
        print("%-26s %10s %10s %8s  %s" % (nm, pv, "—", "", why))
        continue
    d = "" if pv is None else "%+.1f %%" % (100 * (pv - mv) / mv)
    flag = (
        ""
        if tol is None or pv is None
        else ("  合格" if abs(pv - mv) / mv <= tol else "  不合格")
    )
    print("%-26s %10s %10s %8s%s  %s" % (nm, pv, mv, d, flag, why))
print(
    "\n回代：把实测的现算（P 表 = 5,417 ÷ 实测现算）、D 每步系数（实测每步 ÷ 模型）代进 ../20261130-p15d1-review/reg_p15f.py，在 1,632 路重放，看剩下的差在哪一项。"
)
if "uncached" in M:
    ps = 5417.2372 / M["uncached"]
    cs = M.get("step_factor", 1.05)
    print(
        "建议的回代命令（在新栈 case 目录）：python3 -B %s/../20261130-p15d1-review/reg_p15f.py %s/recon_fx1.json 回代:1632:%.4f:%.4f:-"
        % (H, H, ps, cs)
    )
