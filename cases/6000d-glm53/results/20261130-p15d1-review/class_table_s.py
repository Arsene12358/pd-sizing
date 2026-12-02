#!/usr/bin/env python3
"""p15d1 复盘：按 kvcache 11-30 要的口径（共享前缀 S）给回放分类，限速（客户端晚 40 s）和不限速各一份。
不按会话 id 分流（kvcache 指出那个口径在实测一侧不对），只用回放逐请求记录里的 hit、S、原因。
  组：有命中 / 命中 0 且 S >= 2,048 / 命中 0 且 S < 2,048
  可救回 = max(0, floor256(min(S, isl - 1)) - 实际续接深度)，和 rerun_replay.py 的“共享前缀里没续接上的”同一个算法
  子会话第一个请求（child_first）且 S >= 2,048：命中比例；没命中的按回放记的原因分
用法：python3 class_table_s.py > class_table_s.txt"""

import collections, gzip, json, os

H = os.path.dirname(os.path.abspath(__file__))
SRC = [
    ("回放·登记（不限速）", "p15d1.replay.compact.json.gz"),
    ("回放·客户端晚 40 s（限速）", "p15d1_lag40.replay.compact.json.gz"),
]
WHY = {
    "other engine": "提供者在别的引擎上，存储里也没有",
    "not run": "提供者本次没跑",
    "late": "提供者还没算完",
    "evicted": "状态被挤掉",
    "kv evicted": "KV 被挤掉",
    None: "路径上没有状态点（续接点规则）",
}
for nm, f in SRC:
    A = json.load(gzip.open(os.path.join(H, f)))
    P = [r for r in A if r[3] == "p"]
    n = len(P)
    G = collections.Counter()
    T = collections.Counter()
    SV = collections.Counter()
    cf = collections.Counter()
    cfwhy = collections.Counter()
    cfmiss = 0
    cfsv = 0
    for r in P:
        isl, got, S, ck, child_first = r[7], r[8], r[17] or 0, r[12], r[18]
        miss = isl - got
        sv = max(0, (min(S, isl - 1) // 256) * 256 - got)
        g = (
            "有命中"
            if got > 0
            else ("命中 0，S >= 2,048" if S >= 2048 else "命中 0，S < 2,048")
        )
        G[g] += 1
        T[g] += miss
        SV[g] += sv
        if child_first and S >= 2048:
            cf["n"] += 1
            cf["hit"] += got > 0
            if got == 0:
                cfwhy[WHY.get(ck, "其他：" + str(ck))] += 1
                cfmiss += miss
            cfsv += sv
    print(
        "== %s：窗口内 %d 个请求，现算 %.0f / 请求，其中可救回 %.0f，必须算 %.0f"
        % (
            nm,
            n,
            sum(T.values()) / n,
            sum(SV.values()) / n,
            (sum(T.values()) - sum(SV.values())) / n,
        )
    )
    for g in ("有命中", "命中 0，S >= 2,048", "命中 0，S < 2,048"):
        print(
            "  %-18s 请求占比 %6.2f %%  现算摊到每请求 %6.0f  其中可救回 %6.0f"
            % (g, 100 * G[g] / n, T[g] / n, SV[g] / n)
        )
    print(
        "  子会话第一个请求且 S >= 2,048：%d 个（占窗口 %.2f %%），命中 %.1f %%；没命中的现算摊到每请求 %.0f；这类的可救回摊到每请求 %.0f"
        % (cf["n"], 100 * cf["n"] / n, 100 * cf["hit"] / cf["n"], cfmiss / n, cfsv / n)
    )
    for k, v in cfwhy.most_common():
        print("    没命中：%-24s %6d 个（这类的 %.1f %%）" % (k, v, 100 * v / cf["n"]))
