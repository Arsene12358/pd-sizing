#!/usr/bin/env python3
"""总控 11-30：路由器 cache_aware（门槛 8,192，没有会话粘性）在 fx1 配置下的回放，和 session_aware、只路由主对话分叉比。
fx1 配置：1,632 路，6 PP4 + DEP16，固定 4.20，名额 24，延迟写 N = 2M，存储 4 x 2.8e12，P 表 x0.947（现算约 5,720），每步 x1.05；存储“只有最新一轮”的规则开。
回放 ./lag/（新开关 CACHE_AWARE_TH；全关 = dly/）。单进程。
用法（在新栈 case 目录）：python3 cache_aware.py OUT.json"""

import collections, json, os, sys, time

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
SW = {}
_run = sizing.run


def run(job, keep=False):
    RA.STORE_LATEST_ONLY = SW.get("latest", True)
    RA.FORK_ROUTE = SW.get("fork", False)
    RA.CACHE_AWARE_TH = SW.get("ca")
    RA.CA_TRACE_PREFIX = SW.get("trace", False)
    RA.CLIENT_LAG = 0.0
    s, res = _run(job, keep=True)
    KEEP["res"] = res
    return (s, res)


sizing.run = run
CASES = [
    ("fx1 登记（session_aware，“只有最新一轮”关）", dict(latest=False)),
    ("session_aware（“只有最新一轮”开）", {}),
    ("只路由主对话分叉", dict(fork=True)),
    ("cache_aware，门槛 8,192", dict(ca=8192)),
    ("cache_aware，门槛 65,536", dict(ca=65536)),
    (
        "cache_aware 8,192 + 同一条 trace 的各路共用系统前缀（上界）",
        dict(ca=8192, trace=True),
    ),
]
CASES += [
    ("cache_aware，门槛 16,384", dict(ca=16384)),
    ("cache_aware，门槛 32,768", dict(ca=32768)),
]
if len(sys.argv) > 2:
    CASES = CASES[int(sys.argv[2]) :]  # 只跑从第几组起的
out = []
for name, sw in CASES:
    SW.clear()
    SW.update(sw)
    t = time.time()
    r = pin4.job(dict(name=name, cfg=IN["cfg"], kp=6, lanes=1632, over=BASE))
    res = KEEP["res"]
    t0, t1 = res["T_p"], res["T_p"] + res["wall"]
    prof = [x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1]
    n = len(prof)
    tok = collections.Counter()
    cnt = collections.Counter()
    for x in prof:
        tok[x["engine"]] += x["miss"]
        cnt[x["engine"]] += 1
    tk = [tok[e] / res["wall"] for e in range(6)]
    mean = sum(tk) / 6
    byst = collections.defaultdict(list)
    for x in sorted(res["records"], key=lambda x: x["t_start"] or 0):
        if x["t_start"] is not None:
            byst[(x["tree"], x["stream"])].append(x)
    moved = tot = 0
    for rs in byst.values():
        for a, b in zip(rs, rs[1:]):
            if t0 <= b["t_start"] < t1:
                tot += 1
                moved += a["engine"] != b["engine"]
    row = dict(
        name=name,
        switches=sw,
        per_gpu=round(r["per_gpu"], 1),
        uncached_replay=round(r["uncached"]),
        uncached_equivalent=round(r["uncached"] / 0.947),
        ttft_p50=round(r["ttft_p50"], 2),
        ttft_p90=round(r["ttft_p90"], 2),
        tpot=round(r["tpot_p50"], 2),
        p_load=round(r["p_util"], 3),
        per_card=round(r["per_card"], 2),
        p_tok_s_by_engine=[round(v) for v in tk],
        p_max_over_mean=round(max(tk) / mean, 3),
        p_min_over_mean=round(min(tk) / mean, 3),
        requests_by_engine=[cnt[e] for e in range(6)],
        continuation_moved_engine=round(moved / max(1, tot), 4),
        by_prefix_share=round(sum(1 for x in prof if x.get("ca_by_prefix")) / n, 4)
        if sw.get("ca")
        else None,
        blocks_ttft_p90=[round(b["ttft_p90"], 1) for b in r["blocks"]],
        seconds=round(time.time() - t),
    )
    for kind in ("fa", "sa"):
        cf = [
            x
            for x in prof
            if x.get("child_first")
            and x["stream"].startswith(kind)
            and (x.get("S") or 0) >= 2048
        ]
        row[kind + "_child_first_hit"] = "%d 个，命中 %.1f %%" % (
            len(cf),
            100 * sum(1 for x in cf if x["isl"] - x["miss"] > 0) / max(1, len(cf)),
        )
    out.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
