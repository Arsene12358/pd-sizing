#!/usr/bin/env python3
"""下一次打包运行的预测：每个杠杆单独一份，合起来一份。基线用 fx1 校准过的输入。单进程回放（../20261130-p15d1-review/lag/，新开关全关 = dly/）。
配置同 fx1：6 PP4 + DEP16（名额 24），固定 4.20，延迟写 N = 2M，存储 4 x 2.8e12，aiperf spread，3,600 s。
CALIB.json（fx1 出数后填，每项注明出处）：
  uncached       校准后每请求现算（实测）；P 表 = 5,417.2372 / uncached
  p_coef         P 的端到端系数（实测 P 到头时每引擎 tok/s ÷ 单压 25,260；没到头就填 1.0 并注明）
  curve_scale    D 每步系数（实测每步 ÷ 模型；没有就 1.05）
  latest         存储“只有最新一轮”的规则开不开（true / false）
杠杆（总控 11-30 的单子）：
  route_lo / route_hi   缓存感知路由：每请求现算 −225 / −534（按 P 表折算）
  pabc_lo / pabc_hi     prefill 的 A / B / C 开关：P +2 % / +3.5 %
  dcheck                D 的 input_ids 校验加速：只给前端留余量。fx1 量到前端在 30 req/s 下稳定，回放里不改变任何输入，所以结果同基线（照登记，写明理由）
  all_lo / all_hi       合起来
选路数：在 GRID 上从小往大扫（每步 x curve_scale），取满足 P 负载 <= 0.90、首 token p90 <= 15 s、TPOT p50 <= 15.4 ms 的最大路数；第一次不满足就停。
用法（在新栈 case 目录）：python3 next_pack.py CALIB.json OUT.json [杠杆名 ...] [--grid 1600,1664,...] [--dry]"""

import json, os, sys, time

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "../20261130-p15d1-review")
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(R, "lag")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

RA = pin4.RA
IN = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))
D = IN["decode"]
argv = sys.argv[1:]
skip = {i + 1 for i, a in enumerate(argv) if a == "--grid"}
args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
C = json.load(open(args[0]))
OUT = args[1]
pick_only = args[2:]
GRID = [1568, 1632, 1696, 1760, 1824, 1888]
for i, a in enumerate(sys.argv):
    if a == "--grid":
        GRID = [int(x) for x in sys.argv[i + 1].split(",")]
DRY = "--dry" in sys.argv
U = C["uncached"]
ps0 = 5417.2372 / U * C.get("p_coef", 1.0)
cs = C.get("curve_scale", 1.05)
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
    curve_scale=cs,
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN[k]
    )
_run = sizing.run


def run(job, keep=False):
    RA.STORE_LATEST_ONLY = bool(C.get("latest"))
    RA.CLIENT_LAG = 0.0
    return _run(job, keep=keep)


sizing.run = run
route = lambda d: U / (U - d)
LEVERS = {
    "base": ("基线（fx1 校准）", 1.0),
    "route_lo": ("缓存感知路由，现算 −225", route(225)),
    "route_hi": ("缓存感知路由，现算 −534", route(534)),
    "pabc_lo": ("prefill A/B/C，P +2 %", 1.02),
    "pabc_hi": ("prefill A/B/C，P +3.5 %", 1.035),
    "dcheck": ("D 的 input_ids 校验加速（回放里不改输入）", 1.0),
    "all_lo": ("合起来（低）", route(225) * 1.02),
    "all_hi": ("合起来（高）", route(534) * 1.035),
}
todo = pick_only or list(LEVERS)
ok = lambda x: x["p_util"] <= 0.90 and x["ttft_p90"] <= 15.0 and x["tpot_p50"] <= 15.4
res = []
for key in todo:
    name, f = LEVERS[key]
    rows = []
    t = time.time()
    for L in GRID[:1] if DRY else GRID:
        r = pin4.job(
            dict(
                name=name,
                cfg=IN["cfg"],
                kp=6,
                lanes=L,
                over=dict(BASE, p_scale=ps0 * f),
            )
        )
        x = dict(
            lanes=L,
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
        x["ok"] = ok(x)
        rows.append(x)
        print(
            "  %-30s %5d 路：%6.1f /GPU  TPOT %5.2f  首 token p50 %5.2f p90 %5.2f  P %.3f  每卡 %5.2f  %s"
            % (
                name,
                L,
                x["per_gpu"],
                x["tpot_p50"],
                x["ttft_p50"],
                x["ttft_p90"],
                x["p_util"],
                x["per_card"],
                "过" if x["ok"] else "不过",
            ),
            flush=True,
        )
        if not x["ok"]:
            break
    good = [x for x in rows if x["ok"]]
    pick = good[-1] if good else None
    res.append(
        dict(
            key=key,
            name=name,
            p_scale=round(ps0 * f, 4),
            uncached_equivalent=round(U / f),
            curve_scale=cs,
            latest=bool(C.get("latest")),
            pick=pick,
            scan=rows,
            d_bound=bool(pick and pick["per_card"] >= 23.0),
            seconds=round(time.time() - t),
        )
    )
base = next((x["pick"] for x in res if x["key"] == "base"), None)
print(
    "\n%-34s %6s %7s %7s %7s %6s %6s"
    % ("", "路数", "每GPU", "对基线", "TPOT", "首p90", "P")
)
for x in res:
    p = x["pick"]
    if not p:
        print("%-34s 网格最低一档就不过" % x["name"])
        continue
    print(
        "%-34s %6d %7.1f %7s %7.2f %6.2f %6.3f%s"
        % (
            x["name"],
            p["lanes"],
            p["per_gpu"],
            ("%+.1f %%" % (100 * (p["per_gpu"] / base["per_gpu"] - 1))) if base else "",
            p["tpot_p50"],
            p["ttft_p90"],
            p["p_util"],
            "  D 名额将满" if x["d_bound"] else "",
        )
    )
json.dump(
    dict(
        registered_at=time.strftime("%Y-%m-%d %H:%M"),
        calib=C,
        grid=GRID,
        rule="P <= 0.90, 首 token p90 <= 15 s, TPOT p50 <= 15.4 ms（每步 x curve_scale）",
        dry=DRY,
        levers=res,
    ),
    open(OUT, "w"),
    indent=1,
    ensure_ascii=False,
)
