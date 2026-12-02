#!/usr/bin/env python3
"""（pd-sizing 复盘用的副本，原件在 kvcache/results/20261130-p15d1-gap/sizing_expect/rerun_replay.py；改了：回放用 ./lag/，环境变量 LAG 给客户端加固定延迟，输出写在本目录）
在本机把 sizing 登记用的那一次回放原样重跑一遍，只为把登记文件里没存的东西打出来：
逐请求记录、回放自己的未命中原因分类、以及和 ../gap_classes.py 同口径的分类表（好和 ../classes.txt 并排看）。
不连集群；不往别的目录写任何文件（不取 sizing 的锁、不写 .pyc）；回放代码、配置、数据集都只读。

用法：python3 rerun_replay.py WHICH
  p15d1        r10_p15s_on_1712.json 的输入 + 每步 x1.05（登记里 “what I expect to be measured” 那一行，uncached 5417.2372）
  p15d1_method 同上，不乘 1.05（登记的 method 行，uncached 5401.2988）
  p15d1_notail p15d1 去掉回放里的尾检查点规则（cold_t=False），其余不变：登记里没有这一项，是这次新算的对照
  p15r1        r9_p15r1_680.json 的输入（登记的 method 行，uncached 6135.354）
输出（都在本目录）：WHICH.replay.compact.json.gz、WHICH.replay_classes.txt、WHICH.replay_summary.json
"""

import bisect, collections, gzip, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
PIN4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
CASE = "/Users/yuanzhe/Desktop/codex_workspace/toklin/pdsize-tester-r1/cases/6000d-glm53-newstack"
which = sys.argv[1]
os.chdir(CASE)  # pin4.py / sizing.py 要从 case 目录跑（配置里的相对路径）
os.environ["PIN4_RA_DIR"] = os.path.join(
    HERE, "lag"
)  # pd-sizing 复盘：dly/ 的副本，只多一个开关 CLIENT_LAG（=0 时和 dly/ 完全一样）
sys.path.insert(0, PIN4)
import pin4, sizing  # noqa: E402

RA = pin4.RA
LAG = float(os.environ.get("LAG", "0"))
RA.CLIENT_LAG = LAG  # 客户端晚 LAG 秒收到每个结果（模拟 p15d1 的送出积压）

if which.startswith("p15d1"):
    IN = json.load(open(os.path.join(PIN4, "r10_p15s_on_1712.json")))
    REG = os.path.join(PIN4, "r10_p15s_on_1712.out.json")
    keys = ("gate", "dataset", "cold_t", "table", "l3_delay_tokens")
else:
    IN = json.load(open(os.path.join(PIN4, "r9_p15r1_680.json")))
    REG = os.path.join(PIN4, "r9_p15r1_680.out.json")
    keys = ("host_kv", "table", "p_scale", "burst", "gate", "dataset", "cold_t")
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
)
for k in keys:
    if IN.get(k) is not None:
        BASE[k] = IN[k]
if D.get("reserve") is not None:
    BASE["reserve"] = D["reserve"]
# 登记文件里的数据集 / P 表路径指向旧 session 的 scratchpad；这里换成 ~/toklin-work/pdsize_pin4 下的同名副本（数据集 md5 相同；P 表只多了一个不参与计算的说明字段）
for k in ("dataset", "table"):
    if k in BASE:
        BASE[k] = os.path.join(PIN4, BASE[k].split("/scratchpad/pin4/")[1])
if which.startswith("p15d1") and which != "p15d1_method":
    BASE["curve_scale"] = 1.05
if which == "p15d1_notail":
    BASE["curve_scale"] = 1.05
    BASE["cold_t"] = False
reg = json.load(open(REG))
want = (
    reg["known_gaps_not_in_ranges"][0]["uncached"]
    if (which == "p15d1" and LAG == 0)
    else None
)

keep = {}
_run = sizing.run


def run(job, keep_=False, **kw):
    s, res = _run(job, keep=True)
    keep["s"] = s
    keep["res"] = res
    return (s, res)


sizing.run = lambda job, keep=False: run(job, keep)
out = pin4.job(
    dict(name=which, cfg=IN["cfg"], kp=IN["kp"], lanes=IN["force_lanes"], over=BASE)
)
s, res = keep["s"], keep["res"]
os.chdir(HERE)
W = []  # 输出行


def P(x=""):
    W.append(x)
    print(x)


P(
    "%s：%d 路，%d 个 PP4，客户端延迟 %.0f s，回放 %s"
    % (which, IN["force_lanes"], IN["kp"], LAG, RA.__file__)
)
which = which + ("_lag%d" % LAG if LAG else "")
P(
    "  每请求现算（窗口内开始的请求）= %.4f；登记值 = %s；%s"
    % (
        out["uncached"],
        want,
        "逐位一致"
        if want is not None and abs(out["uncached"] - want) < 5e-4
        else ("登记里没有这一项" if want is None else "和登记值不一致！"),
    )
)
P(
    "  每 GPU %.1f，TPOT p50 %.2f ms，首 token p90 %.2f s，P 负载 %.3f，命中率 %.4f，存储读回 %.1f token / 请求"
    % (
        out["per_gpu"],
        out["tpot_p50"],
        out["ttft_p90"],
        out["p_util"],
        out["hit"],
        out["l3_tokens"],
    )
)
P(
    "  回放的缓存开关：CACHE_RULE=%s DYN_CKPT=%s SAME_ENGINE=%s NO_CHILD_COLD=%s KV_CAP=%s COLD_T=%s L3_DELAY_TOKENS=%s GATE_P=%s"
    % (
        RA.CACHE_RULE,
        RA.DYN_CKPT,
        RA.SAME_ENGINE,
        RA.NO_CHILD_COLD,
        RA.KV_CAP,
        RA.COLD_T,
        RA.L3_DELAY_TOKENS,
        RA.GATE_P,
    )
)
P("  L3=%s" % json.dumps({k: v for k, v in (RA.L3 or {}).items() if k != "source"}))
P(
    "  P 引擎：state_slots=%s max_running=%s chunk=%s policy=%s aging=%s requests_per_forward=%s"
    % tuple(
        sizing.CFG["prefill"][k]
        for k in (
            "state_slots",
            "max_running",
            "chunk",
            "schedule_policy",
            "aging_factor",
            "requests_per_forward",
        )
    )
)
P(
    "  主机层 KV 峰值占容量：%s；存储第一次淘汰（任何 / 本次写的），秒：%s / %s"
    % (
        s.get("host_kv_peak_share"),
        out.get("l3_first_eviction"),
        out.get("l3_first_own_eviction"),
    )
)

t0 = res["T_p"]
wall = res["wall"]
t1 = t0 + wall
grace = res["grace"]
recs = sorted(res["records"], key=lambda x: x["t_start"])
prof = [x for x in recs if not x["primer"] and t0 <= x["t_start"] < t1]
N = len(prof)
done = [x for x in prof if x["t_end"] is not None and x["t_end"] <= t1 + grace]
P(
    "  窗口内开始 %d 个请求（其中客户端会记录的，即窗口后 %d s 内结束的 %d 个，现算 %.1f / 请求）；prompt %.0f / 请求"
    % (
        N,
        grace,
        len(done),
        sum(x["miss"] for x in done) / max(1, len(done)),
        sum(x["isl"] for x in prof) / N,
    )
)

# ---- 逐请求文件：前 10 列和实测的 raw/<TAG>.compact.json.gz 同义，后面是回放独有的列 ----
rows = []
for x in recs:
    ph = (
        "w"
        if (x["primer"] or x["t_start"] < t0)
        else ("p" if x["t_start"] < t1 else "a")
    )
    rows.append(
        [
            x["tree"] + "/" + x["stream"],
            int(x["id"].rstrip("p").rsplit("/", 1)[1]),
            0 if x["stream"] == "main" else 1,
            ph,
            round(x["t_start"] - t0, 3),
            None if x["t_end"] is None else round(x["t_end"] - x["t_start"], 3),
            None if x["t_first"] is None else round(x["t_first"] - x["t_start"], 3),
            x["isl"],
            x["isl"] - x["miss"],
            x["osl"],
            x["engine"],
            bool(x.get("cold")),
            x.get("ck"),
            bool(x.get("via_t")),
            x.get("l3_tokens") or 0,
            bool(x.get("l3_ckpt")),
            x.get("K"),
            x.get("S"),
            bool(x.get("child_first")),
            bool(x["primer"]),
        ]
    )
json.dump(rows, gzip.open(which + ".replay.compact.json.gz", "wt"))


# ---- 回放自己的分类（按机制，互斥，优先级从上到下）----
def cls(x):
    if x.get("cold"):
        return "A 流首整段现算（根流在本次运行里的第一个请求，规则规定）"
    if x.get("ck"):
        return {
            "not run": "B1 最深状态点的提供者本次没跑（在 t* 之前，也不是预热 primer）",
            "late": "B2 提供者的 prefill 还没算完",
            "other engine": "B3 提供者在别的 P 引擎上，存储里也没有",
            "evicted": "B4 状态被淘汰（主机状态槽名单外，存储里也没有）",
            "kv evicted": "B5 KV 被淘汰（主机层和存储都没有）",
        }[x["ck"]]
    if (
        x["miss"] >= x["isl"]
    ):  # 数据集里这条 prompt 的路径上没有状态点（K=0）。再按它和更早请求的最长共享前缀 S 分：S 小 = 本来就没有共享前缀；S 大 = 有共享前缀，但前缀里没有状态点（续接点规则）
        g = (min(x.get("S") or 0, x["isl"] - 1) // 256) * 256
        return (
            "C1 路径上无状态点，共享前缀 S < 2,048（本来就没有可共享的）"
            if g < 2048
            else "C2 路径上无状态点，但共享前缀 S >= 2,048（有前缀、没有续接点）"
        )
    rb = bool(x.get("l3_tokens") or x.get("l3_ckpt"))
    if x.get("via_t"):
        return "D2 续接在尾检查点" + ("，经存储读回" if rb else "，主机层")
    return "D1 续接在常规状态点" + ("，经存储读回" if rb else "，主机层")


C = collections.Counter()
T = collections.Counter()
I = collections.Counter()
LO = collections.Counter()
RB = collections.Counter()
Z = collections.Counter()
SG = collections.Counter()
KD = collections.Counter()
FS = collections.Counter()
first_of = {}
for x in recs:
    first_of.setdefault(
        (x["tree"], x["stream"]), x["id"]
    )  # 每条流在本次回放里最早开始的请求（primer 也算）
for x in prof:
    c = cls(x)
    C[c] += 1
    T[c] += x["miss"]
    I[c] += x["isl"]
    RB[c] += x.get("l3_tokens") or 0
    Z[c] += x["miss"] >= x["isl"]
    got = x["isl"] - x["miss"]
    SG[c] += max(
        0, (min(x.get("S") or 0, x["isl"] - 1) // 256) * 256 - got
    )  # 共享前缀（256 格）里没续接上的 token：每个分叉点都有状态时还能省的量
    KD[c] += x["stream"] != "main"
    FS[c] += first_of[(x["tree"], x["stream"])] == x["id"]
    if x.get("ck") and x.get("K"):
        LO[c] += x["K"] - (x["isl"] - x["miss"])
P()
P(
    "回放自己的分类（窗口内开始的 %d 个请求；“摊到每请求”各行相加 = %.1f）"
    % (N, sum(T.values()) / N)
)
P(
    "  列：请求数 | 占比 % | 现算摊到每请求 | 类内平均现算 | 类内平均 prompt | 因该原因多算的（K - 实际续接深度）摊到每请求 | 共享前缀里没续接上的摊到每请求 | 存储读回的 KV token 摊到每请求 | 整段现算的个数 | 子会话流（fa*/sa*）的个数 | 是该流在本次运行里第一个请求的个数"
)
for c in sorted(C):
    P(
        "  %s\n      %7d | %6.2f | %8.1f | %8.0f | %8.0f | %8.1f | %8.1f | %8.1f | %6d | %6d | %6d"
        % (
            c,
            C[c],
            100 * C[c] / N,
            T[c] / N,
            T[c] / C[c],
            I[c] / C[c],
            LO[c] / N,
            SG[c] / N,
            RB[c] / N,
            Z[c],
            KD[c],
            FS[c],
        )
    )
P(
    "  合计：现算 %.1f / 请求；共享前缀里没续接上的 %.1f / 请求；存储读回 %.1f / 请求"
    % (sum(T.values()) / N, sum(SG.values()) / N, sum(RB.values()) / N)
)
P(
    "  说明：B 类的“其中丢的”= 数据集里最深可用状态点 K 减去实际续接深度，即因为该原因多算的 token；B 类其余部分和 D 类一样是续接点之后的正常现算。"
)
P(
    "  回放 summarize() 的同名量：lost_by=%s；lost_tokens_by（每请求）=%s；cold_tokens=%.1f；whole_share=%.4f；l3_read_share=%.4f；l3_kv_read_share=%.4f"
    % (
        s["lost_by"],
        {k: round(v, 1) for k, v in s["lost_tokens_by"].items()},
        s["cold_tokens"],
        s["whole_share"],
        s["l3_read_share"],
        s["l3_kv_read_share"],
    )
)
P(
    "  pin4 的同名量：whole_per_hour=%.0f whole_tokens_per_request=%.1f whole_mean_tokens=%.0f via_t_per_hour=%.0f via_t_mean_uncached=%.0f via_t_mean_prompt=%.0f（这几项只数客户端会记录的请求）"
    % tuple(
        out[k]
        for k in (
            "whole_per_hour",
            "whole_tokens_per_request",
            "whole_mean_tokens",
            "via_t_per_hour",
            "via_t_mean_uncached",
            "via_t_mean_prompt",
        )
    )
)
# 尾检查点受益的请求
vt = [x for x in prof if x.get("via_t")]
if vt:
    got = [x["isl"] - x["miss"] for x in vt]
    kk = [x.get("K") or 0 for x in vt]
    P()
    P(
        "尾检查点：窗口内 %d 个请求（%.2f %%）续接在尾检查点上；平均 prompt %.0f，平均续接深度 %.0f，平均现算 %.0f；按流：%s"
        % (
            len(vt),
            100 * len(vt) / N,
            sum(x["isl"] for x in vt) / len(vt),
            sum(got) / len(vt),
            sum(x["miss"] for x in vt) / len(vt),
            dict(collections.Counter(x["stream"][:2] for x in vt)),
        )
    )
    P(
        "  其中数据集里常规最深状态点 K=0 的 %d 个（没有尾检查点就整段现算）；续接深度比 K 深的 %d 个；sum(续接深度 - K 且 > 0) 摊到每请求 = %.1f token（下限：假设常规状态点都在）"
        % (
            sum(1 for k in kk if k == 0),
            sum(1 for g, k in zip(got, kk) if g > k),
            sum(max(0, g - k) for g, k in zip(got, kk)) / N,
        )
    )
    E_ = [0, 256, 1024, 2048, 6144, 16384, 65536, 10**9]
    h = collections.Counter(bisect.bisect_right(E_, x["miss"]) - 1 for x in vt)
    P(
        "  这些请求的现算量分档："
        + "，".join(
            "[%d,%s) %d" % (E_[i], E_[i + 1] if E_[i + 1] < 10**9 else "inf", h[i])
            for i in sorted(h)
        )
    )

# ---- 和 ../gap_classes.py 同口径（流 = (tree, stream)，primer 算前驱，只数窗口内开始的；CUT=2000）----
CUT = 2000
starts = [x["t_start"] for x in recs]
S = collections.defaultdict(list)
for x in recs:
    S[(x["tree"], x["stream"])].append(x)
EDGES = [0, 256, 1024, 2048, 6144, 16384, 65536, 10**9]
n = 0
T2 = collections.Counter()
C2 = collections.Counter()
H = [[0, 0] for _ in EDGES[1:]]
B = collections.defaultdict(collections.Counter)
for (tree, st), rs in S.items():
    for j, b in enumerate(rs):
        if b["primer"] or not (t0 <= b["t_start"] < t1):
            continue
        n += 1
        miss = b["miss"]
        hit = b["isl"] - b["miss"]
        if j == 0:
            c = ("first_root" if st == "main" else "first_child") + (
                "_hit" if hit > 0 else "_zero"
            )
        elif hit > 0:
            c = "hit"
            k = bisect.bisect_right(EDGES, miss) - 1
            H[k][0] += 1
            H[k][1] += miss
        else:
            others = bisect.bisect_left(starts, b["t_start"]) - bisect.bisect_right(
                starts, rs[j - 1]["t_start"]
            )
            c = "zero_far" if others >= CUT else "zero_near"
        C2[c] += 1
        T2[c] += miss
        kb = int((b["t_start"] - t0) // 600)
        B[kb]["n"] += 1
        B[kb][c] += miss
P()
P(
    "和 ../gap_classes.py 同口径（回放侧；流 = (tree, stream)，根 = main 流，子会话 = fa*/sa* 流）：窗口 %d 个请求，%d 条流，现算 %.0f / 请求"
    % (n, len(S), sum(T2.values()) / n)
)
NAME = [
    ("hit", "接续，有命中"),
    ("zero_near", "接续，命中 0，间隔短"),
    ("zero_far", "接续，命中 0，间隔长"),
    ("first_root_zero", "流首，根，命中 0"),
    ("first_root_hit", "流首，根，有命中"),
    ("first_child_zero", "流首，子会话，命中 0"),
    ("first_child_hit", "流首，子会话，有命中"),
]
for c, nm in NAME:
    P(
        "  %-18s 请求 %6d (%5.2f %%)  摊到每请求 %6.0f  类内平均 %8.0f"
        % (nm, C2[c], 100 * C2[c] / n, T2[c] / n, T2[c] / C2[c] if C2[c] else 0)
    )
P("  接续有命中的请求，按现算量分档（请求占比 / 摊到每请求）：")
for (lo, hi), h in zip(zip(EDGES, EDGES[1:]), H):
    P(
        "    [%6d, %s)  %6d (%5.2f %%)  %6.0f"
        % (lo, "%6d" % hi if hi < 10**9 else "   inf", h[0], 100 * h[0] / n, h[1] / n)
    )
P("  每 10 分钟摊到每请求：")
for k, v in sorted(B.items()):
    P(
        "    块 %d  n %5d  " % (k, v["n"])
        + "  ".join(
            "%s %5.0f" % (c, v[c] / v["n"]) for c, _ in NAME if c != "first_root_hit"
        )
    )
open(which + ".replay_classes.txt", "w").write("\n".join(W) + "\n")
json.dump(
    dict(
        which=which,
        registered_uncached=want,
        pin4={k: v for k, v in out.items() if k not in ("cards", "blocks")},
        blocks=out["blocks"],
        summarize={
            k: s[k]
            for k in (
                "uncached_mean",
                "hit_rate",
                "whole_share",
                "lost_by",
                "lost_tokens_by",
                "lost_tokens_mean",
                "cold_tokens",
                "l3_read_share",
                "l3_kv_read_share",
                "l3_wait_mean",
                "host_kv_peak_share",
                "child_first",
                "recomputed_share",
            )
        },
        over={k: v for k, v in BASE.items() if k not in ("curve",)},
    ),
    open(which + ".replay_summary.json", "w"),
    indent=1,
)
