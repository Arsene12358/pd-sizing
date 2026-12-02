#!/usr/bin/env python3
"""fx2（2026-12-01 01:00 起的端到端）的预测：每个杠杆单独一份，合起来一份，单进程回放。
基线 = fx1 校准过的回放：p15d1 登记的输入（6 PP4 + DEP16，固定 4.20，延迟写 2M，存储 4 x 2.8e12），P 表 x0.947（每请求现算 = fx1 实测 5,644），
D 每步 x1.073（decode 用 fx1 实测每步拟合的；按它重放 fx1：589 / TPOT 15.31，实测 593.1 / 15.30）。
杠杆（IN.json 给值，每项注明出处）：
  d_step_rel   D 每步相对缩短（#4 的 W+K 对 A，每卡 24 条时），乘到曲线上：curve_scale = 1.073 x (1 - d_step_rel)
  cap          D 每卡名额（decode 的规则：24 / 25 / 26）
  p_gain       P 饱和吞吐的相对变化（#1 过关的臂对 obs），p_scale = 0.947 x (1 + p_gain)
  route        1 = 路由器 cache_aware 门槛 8,192（回放的 CACHE_AWARE_TH）；0 = session_aware
fastids 在回放里不改输入（fx1 前端 30 req/s 下稳定），单列为 0。
选路数：GRID 上从小往大扫，取 P 负载 <= 0.90、首 token p90 <= 15 s、TPOT p50 <= 15.4 ms 的最大路数；另报 1,632 路时的值（D 填不填得满）。
用法（在新栈 case 目录）：python3 fx2_pred.py IN.json OUT.json [--only 名字,名字] [--grid 1632,1696,...]"""

import json, os, sys, time

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "../20261130-p15d1-review")
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(R, "lag")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

RA = pin4.RA
IN0 = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))
D = IN0["decode"]
args = sys.argv[1:]
C = json.load(open(args[0]))
OUT = args[1]
ONLY = None
GRID = [1632, 1696, 1760, 1824, 1888, 1952]
for i, a in enumerate(args):
    if a == "--only":
        ONLY = args[i + 1].split(",")
    if a == "--grid":
        GRID = [int(x) for x in args[i + 1].split(",")]
BASE = dict(
    acc=IN0["acc"],
    ranks=D["ranks"],
    gpus=D["gpus"],
    pool=D["pool"],
    curve=sorted(tuple(x) for x in D["curve"]),
    alpha=D["alpha"],
    l3=IN0["l3"],
    reserve=D["reserve"],
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN0[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN0[k]
    )
SW = {}
_run = sizing.run


def run(job, keep=False):
    RA.CACHE_AWARE_TH = 8192 if SW.get("route") else None
    RA.STORE_LATEST_ONLY = False
    RA.CLIENT_LAG = 0.0
    return _run(job, keep=keep)


sizing.run = run


def lever(
    d_step_rel=0.0, cap=24, p_gain=0.0, route=0, kp=6, grid=None, l3_scale=1.0
):  # kp = PP4 台数（总控 11-30：5 台 = 36 卡也要算），grid = 这一份自己的路数网格
    # l3_scale：存储容量相对 fx1（4 台 x 2.8e12 = 1.12e13）的倍数（11-30 23:4x：用户规则不用 PD 集群以外的内存，085 让出）
    return dict(
        over=dict(
            BASE,
            curve_scale=1.073 * (1 - d_step_rel),
            max_running_per_card=cap,
            p_scale=0.947 * (1 + p_gain),
            l3=dict(BASE["l3"], cap_bytes=BASE["l3"]["cap_bytes"] * l3_scale),
        ),
        route=route,
        kp=kp,
        grid=grid,
    )


CASES = []
for name, kw in C["cases"]:
    CASES.append((name, kw))
ok = lambda x: x["p_util"] <= 0.90 and x["ttft_p90"] <= 15.0 and x["tpot_p50"] <= 15.4
res = []
for name, kw in CASES:
    if ONLY and name not in ONLY:
        continue
    L = lever(**kw)
    SW.clear()
    SW["route"] = L["route"]
    rows = []
    t = time.time()
    for lanes in L["grid"] or GRID:
        r = pin4.job(
            dict(name=name, cfg=IN0["cfg"], kp=L["kp"], lanes=lanes, over=L["over"])
        )
        x = dict(
            lanes=lanes,
            **{
                k: round(r[k], 3)
                for k in (
                    "per_gpu",
                    "tpot_p50",
                    "ttft_p50",
                    "ttft_p90",
                    "p_util",
                    "per_card",
                    "done_rate",
                    "uncached",
                )
            },
        )
        x["uncached_equivalent"] = round(x["uncached"] / 0.947)
        x["ok"] = ok(x)
        rows.append(
            x
        )  # 等效现算：P 表 x0.947 代表现算多 1 / 0.947 倍；p_gain 改的是 P 的速度，不改现算
        print(
            "  %-38s %5d 路：%6.1f /GPU  TPOT %5.2f  首 token p50 %5.2f p90 %5.2f  P %.3f  每卡 %5.2f / %d  %s"
            % (
                name,
                lanes,
                x["per_gpu"],
                x["tpot_p50"],
                x["ttft_p50"],
                x["ttft_p90"],
                x["p_util"],
                x["per_card"],
                kw.get("cap", 24),
                "过" if x["ok"] else "不过",
            ),
            flush=True,
        )
        if not x["ok"]:
            break
    good = [x for x in rows if x["ok"]]
    res.append(
        dict(
            name=name,
            levers=kw,
            gpus=16 + 4 * L["kp"],
            pick=good[-1] if good else None,
            at_1632=next((x for x in rows if x["lanes"] == 1632), None),
            scan=rows,
            seconds=round(time.time() - t),
        )
    )
print(
    "\n%-40s %4s %6s %7s %7s %6s %6s %8s"
    % ("", "卡", "路数", "每GPU", "TPOT", "首p90", "P", "每卡")
)
for x in res:
    p = x["pick"]
    if p:
        print(
            "%-40s %4d %6d %7.1f %7.2f %6.2f %6.3f %8.2f"
            % (
                x["name"],
                x["gpus"],
                p["lanes"],
                p["per_gpu"],
                p["tpot_p50"],
                p["ttft_p90"],
                p["p_util"],
                p["per_card"],
            )
        )
    else:
        print(
            "%-40s 1,632 路就不过：%s" % (x["name"], x["scan"][0] if x["scan"] else "")
        )
json.dump(
    dict(
        registered_at=time.strftime("%Y-%m-%d %H:%M"),
        inputs=C,
        grid=GRID,
        rule="P <= 0.90, 首 token p90 <= 15 s, TPOT p50 <= 15.4 ms",
        results=res,
    ),
    open(OUT, "w"),
    indent=1,
    ensure_ascii=False,
)
