#!/usr/bin/env python3
"""p15d1 复盘：按 kvcache 的口径把每请求现算分成三大类，实测和回放并排。
口径（同 kvcache/results/20261130-p15d1-gap/gap_classes.py、zero_big.py）：只数窗口内开始的请求；流里第一个请求 = 流首；其余有命中 = 接续有命中，命中 0 = 接续命中 0。
接续命中 0 再按 prompt 是否 >= 32,768 分；>= 32k 的再按“比此前本流最长的 prompt 短（shorter）/ 不短（longer）”和距本流上一个请求开始的时间分。
回放的流按 kvcache 的“取法乙”：fa* 并进所在 tree 的 main（和实测的流数更接近）。
用法：python3 class_table.py > class_table.txt"""

import collections, gzip, json, os

H = os.path.dirname(os.path.abspath(__file__))
K = os.path.join(H, "../../../../../kvcache/results/20261130-p15d1-gap")
SRC = [
    (
        "实测 p15d1（1,712 路，前端卡住）",
        os.path.join(K, "raw/p15d1.compact.json.gz"),
        False,
    ),
    (
        "回放·登记（前端不卡，24.5 req/s）",
        os.path.join(H, "p15d1.replay.compact.json.gz"),
        True,
    ),
    (
        "回放·客户端晚 40 s 收到结果",
        os.path.join(H, "p15d1_lag40.replay.compact.json.gz"),
        True,
    ),
    (
        "实测 p15r1（680 路，前端不卡，参照）",
        os.path.join(K, "raw/p15r1.compact.json.gz"),
        False,
    ),
]
IDLE = [(0, 30, "<30s"), (30, 120, "30s-2m"), (120, 10**9, ">2m")]


def load(p, merge):
    A = json.load(gzip.open(p))
    out = []
    for r in A:
        if merge:
            tree, st = r[0].rsplit("/", 1)
            if st.startswith("fa"):
                r = [tree + "/main", r[1], 0] + r[3:]
        out.append(r)
    return out


ROWS = [
    "接续有命中",
    "接续命中 0，prompt < 32k",
    "接续命中 0，>= 32k，longer",
    "接续命中 0，>= 32k，shorter",
    "流首，根",
    "流首，子会话",
]
res = []
for nm, p, merge in SRC:
    A = sorted(load(p, merge), key=lambda r: r[4])
    S = collections.defaultdict(list)
    for r in A:
        S[r[0]].append(r)
    n = 0
    C = collections.Counter()
    T = collections.Counter()
    I = collections.Counter()
    IT = collections.Counter()
    gaps = []
    for rs in S.values():
        mx = 0
        for j, b in enumerate(rs):
            if b[3] == "p":
                n += 1
                miss = b[7] - b[8]
                if j == 0:
                    c = "流首，根" if b[2] == 0 else "流首，子会话"
                elif b[8] > 0:
                    c = "接续有命中"
                elif b[7] < 32768:
                    c = "接续命中 0，prompt < 32k"
                else:
                    c = "接续命中 0，>= 32k，" + ("shorter" if b[7] < mx else "longer")
                    idle = b[4] - rs[j - 1][4]
                    k = next(x for lo, hi, x in IDLE if lo <= idle < hi)
                    I[(c[-7:].strip("，"), k)] += 1
                    IT[(c[-7:].strip("，"), k)] += miss
                C[c] += 1
                T[c] += miss
                if j:
                    gaps.append(b[4] - rs[j - 1][4])
            mx = max(mx, b[7])
    gaps.sort()
    res.append(
        dict(
            name=nm,
            n=n,
            total=sum(T.values()) / n,
            C=C,
            T=T,
            I=I,
            IT=IT,
            gap_p50=gaps[len(gaps) // 2],
        )
    )
print("每格：摊到每请求的现算 token（请求占比 %）")
print("%-28s" % "" + "".join("%-34s" % r["name"][:16] for r in res))
for row in ROWS:
    print(
        "%-28s" % row
        + "".join(
            "%-34s"
            % ("%6.0f (%5.2f %%)" % (r["T"][row] / r["n"], 100 * r["C"][row] / r["n"]))
            for r in res
        )
    )
print(
    "%-28s" % "合计"
    + "".join("%-34s" % ("%6.0f（%d 个请求）" % (r["total"], r["n"])) for r in res)
)
print(
    "%-28s" % "同一流相邻请求的间隔 p50, s"
    + "".join("%-34s" % ("%.1f" % r["gap_p50"]) for r in res)
)
print()
print(">= 32k 的接续命中 0，按距本流上一个请求开始的时间分：个数 / 摊到每请求")
for rel in ("longer", "shorter"):
    for r in res:
        print(
            "  %-8s %-34s" % (rel, r["name"][:16])
            + " | ".join(
                "%s %4d / %4.0f" % (k, r["I"][(rel, k)], r["IT"][(rel, k)] / r["n"])
                for _, _, k in IDLE
            )
        )
