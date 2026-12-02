#!/usr/bin/env python3
"""12-02 并行研发建模脚本（本机 <=4 进程运行，零触碰集群与 079）：
1. r9_next_wave.json / .txt：15 ms 档下一轮冲击 670–700+ tok/s/GPU 演进矩阵（5/6/7/8 PP4 + DEP16，ΔD × ΔP × CAP=26/27 × 存储节点合规边界）。
2. r9_10ms_scout.json / .txt：10 ms 档（TPOT p50 <= 10.50 ms，选点线 <= 10.25 ms，TTFT p90 <= 15.0 s）首轮新栈探路矩阵（DEP16 + 3/4/5/6 PP4 及 DEP8 + 2/3 PP4，CAP=8..14，严格剥离 b<=13 下不生效的 [G1] 宽块 W 与 SE）。

用法（在 ../toklin/pdsize-tester-r1/cases/6000d-glm53-newstack 目录下执行）：
  python3 /path/to/run_r9_and_10ms.py
"""

from __future__ import annotations

import bisect
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV_DIR = os.path.abspath(os.path.join(HERE, "../20261130-p15d1-review"))
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(REV_DIR, "lag2")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))

import pin4  # noqa: E402
import sizing  # noqa: E402

RA = pin4.RA
assert RA.__file__.startswith(os.path.join(REV_DIR, "lag2")), RA.__file__

IN0 = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))
NDK1 = json.load(open(os.path.join(P4, "ndk1_curve.json")))["curve"]
D0 = IN0["decode"]

BASE = dict(
    acc=4.2,
    ranks=D0["ranks"],
    gpus=D0["gpus"],
    pool=D0["pool"],
    curve=sorted(tuple(x) for x in D0["curve"]),
    alpha=D0["alpha"],
    l3=IN0["l3"],
    reserve=D0["reserve"],
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN0[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN0[k]
    )

SW: dict = {}
LAST: dict = {}
_orig_run = sizing.run


def patched_run(job, keep=False):
    RA.CACHE_AWARE_TH = SW.get("ca_th", 8192) if SW.get("route", 1) else None
    RA.STORE_LATEST_ONLY = False
    RA.CLIENT_LAG = 0.0
    RA.WRITE_ON_FREE = False
    RA.L3_STATE_SCALE = 1.0
    RA.FREE_DROPS_HOST = False
    RA.EARLY_SLOT = bool(SW.get("early_slot", 1))
    RA.EARLY_SLOT_EXTRA = int(SW.get("extra", 6))
    RA.OVL_HOLD_STEP = bool(SW.get("hold", 1))
    RA.P_EXTRA_LAT = float(SW.get("p_extra", 0.0))
    out = _orig_run(job, keep=keep)
    if keep:
        LAST["res"] = out[1]
    return out


sizing.run = patched_run


def store_stats(res, cap_bytes, high):
    t0 = res["T_p"]
    t1 = t0 + res["wall"]
    lg = res.get("l3log") or []
    ts = [x[0] for x in lg]
    at = lambda t: (
        sum({e: b for (tt, e, b) in lg[: bisect.bisect_right(ts, t)]}.values())
        if lg
        else 0.0
    )
    win = [
        x
        for x in res["records"]
        if not x["primer"] and x.get("t_wr") is not None and t0 <= x["t_wr"] < t1
    ]
    peak = 0.0
    last = {}
    for tt, e, b in lg:
        last[e] = b
        if t0 <= tt < t1:
            peak = max(peak, sum(last.values()))
    end = at(t1)
    return dict(
        state_write_share=round(
            sum(1 for x in win if x.get("t_ck") is not None) / max(1, len(win)), 4
        ),
        l3_bytes_end=end,
        l3_end_vs_line=round(end / (high * cap_bytes), 4),
        l3_peak_vs_line=round(peak / (high * cap_bytes), 4),
    )


def eval_point(task: dict) -> dict:
    SW.clear()
    SW.update(task["sw"])
    over = task["over"]
    kp = task["kp"]
    lanes = task["lanes"]
    cfg = task["cfg"]
    r = pin4.job(dict(name=task["name"], cfg=cfg, kp=kp, lanes=lanes, over=over))
    l3 = over["l3"]
    x = dict(
        lanes=lanes,
        **{
            k: round(r[k], 3)
            for k in (
                "per_gpu",
                "tpot_p50",
                "tpot_p90",
                "ttft_p50",
                "ttft_p90",
                "p_util",
                "per_card",
                "done_rate",
                "uncached",
                "gpus",
            )
        },
    )
    x["l3_first_eviction"] = r.get("l3_first_eviction")
    x.update(store_stats(LAST["res"], l3["cap_bytes"], l3["high"]))
    R_ = LAST["res"]
    t0_ = R_["T_p"]
    t1_ = t0_ + R_["wall"]
    kl: dict = {}
    pool = over["pool"]
    for tt, rk, u in R_.get("kvlog") or []:
        kl.setdefault(rk, []).append((tt, u))
    smp = []
    for rk, ev in kl.items():
        ev.sort()
        i = 0
        cur = 0
        for ts in range(int(t0_), int(t1_)):
            while i < len(ev) and ev[i][0] <= ts:
                cur = ev[i][1]
                i += 1
            smp.append(cur / pool)
    smp.sort()
    if smp:
        x.update(
            pool_use_mean=round(sum(smp) / len(smp), 3),
            pool_use_p90=round(smp[int(0.9 * len(smp))], 3),
            pool_use_max=round(smp[-1], 3),
        )
    x["kv_wait_share"] = round(r.get("kv_wait_share") or 0, 4)
    nr = R_["ranks"] * (R_["engines"] if isinstance(R_.get("engines"), int) else 1)
    cap = over["max_running_per_card"]
    x["slot_idle_share"] = round(
        sum(
            max(0.0, min(q["t_first"], t1_) - max(q["t_admit"], t0_))
            for q in R_["records"]
            if q.get("t_admit") is not None
            and q.get("t_first") is not None
            and q["osl"] > 1
        )
        / (R_["wall"] * nr * cap),
        4,
    )
    evicts = [e for e in (x["l3_first_eviction"] or []) if e is not None]
    x["ok"] = (
        x["p_util"] <= task["max_p"]
        and x["ttft_p90"] <= task["max_ttft90"]
        and x["tpot_p50"] <= task["max_tpot"]
        and not evicts
    )
    return dict(case_idx=task["case_idx"], pt=x)


def build_15ms_next_wave() -> list[dict]:
    """Build 15ms next-wave evolution cases (all CHUNK=8192 p_extra=0.7, hold=1, early_slot=1).
    Base D savings = 5.47 ms (W 1.07 + D5 0.88 + D6F 1.82 + D7_DEP16 1.70).
    Scan extra_d in {0.0, 1.0, 1.5 (with SE pool 6.69M), 2.0, 3.0} x extra_p in {0%, +2%, +4%}
    across 6 PP4 (40 GPUs, 4 or 5 store nodes), plus 5 PP4 (36 GPUs), 7 PP4 (44 GPUs), 8 PP4 (48 GPUs).
    """
    cases = []

    def add_case(
        name: str,
        kp: int,
        extra_d_ms: float,
        extra_p_pct: float,
        cap: int,
        lanes_grid: list[int],
        store_nodes: int = 4,
        pool: int = 6529664,
    ):
        d_ms = 5.47 + extra_d_ms
        d_step_rel = round(d_ms / 64.93, 5)
        p_gain = round((1.0 + 0.0919) * (1.0 + extra_p_pct / 100.0) - 1.0, 5)
        l3_bytes = store_nodes * 3.2e12
        l3_scale = round(l3_bytes / BASE["l3"]["cap_bytes"], 5)
        over = dict(
            BASE,
            curve_scale=1.073 * (1.0 - d_step_rel),
            max_running_per_card=cap,
            pool=pool,
            p_scale=0.947 * (1.0 + p_gain),
            l3=dict(BASE["l3"], cap_bytes=l3_bytes, low=0.70),
        )
        sw = dict(
            route=1, ca_th=8192, early_slot=1, extra=32 - cap, hold=1, p_extra=0.7
        )
        levers = dict(
            kp=kp,
            route=1,
            l3_scale=l3_scale,
            store_nodes=store_nodes,
            early_slot=1,
            cap=cap,
            extra=32 - cap,
            hold=1,
            p_gain=p_gain,
            p_extra=0.7,
            d_step_rel=d_step_rel,
            pool=pool,
            grid=lanes_grid,
        )
        cases.append(
            dict(
                name=name,
                cfg="configs/r8_15ms.json",
                kp=kp,
                over=over,
                sw=sw,
                levers=levers,
                grid=lanes_grid,
                max_p=0.90,
                max_tpot=15.40,
                max_ttft90=15.0,
            )
        )

    # Group A: 40 GPUs (6 PP4 + DEP16) — full matrix ΔD={0, 1.0, 1.5(SE), 2.0, 3.0} x ΔP={0, 2, 4}%
    # Note: for >=1952 lanes, compare 4 store nodes (12.8TB) vs 5 store nodes (16.0TB, adding 082 which is already in 40-GPU denominator!)
    for extra_d, d_tag, pool in [
        (0.0, "底盘(+0ms)", 6529664),
        (1.0, "ΔD+1.0ms(KV均衡)", 6529664),
        (1.5, "ΔD+1.5ms(SE+池6.69M)", 6687104),
        (2.0, "ΔD+2.0ms(megatile/组合)", 6687104),
        (3.0, "ΔD+3.0ms(SE+megatile+均衡)", 6687104),
    ]:
        for extra_p in (0.0, 2.0, 4.0):
            # Choose tight 2-3 lane points around P<=0.90 & D saturation knee
            if extra_d == 0.0:
                grid26 = [1888, 1952]
                sn = 4
            elif extra_d == 1.0:
                grid26 = [1888, 1952] if extra_p == 0.0 else [1952, 2016]
                sn = 5
            elif extra_d == 1.5:
                grid26 = [1888, 1952] if extra_p == 0.0 else [1952, 2016]
                sn = 5
            elif extra_d == 2.0:
                grid26 = (
                    [1888, 1952]
                    if extra_p == 0.0
                    else ([1952, 2016] if extra_p == 2.0 else [1952, 2016, 2080])
                )
                sn = 5
            else:
                grid26 = (
                    [1888, 1952]
                    if extra_p == 0.0
                    else ([1952, 2016] if extra_p == 2.0 else [2016, 2080])
                )
                sn = 5
            add_case(
                f"【假设】6PP4(40卡,{sn}存) {d_tag} ΔP+{extra_p:.0f}% 名额26",
                kp=6,
                extra_d_ms=extra_d,
                extra_p_pct=extra_p,
                cap=26,
                lanes_grid=grid26,
                store_nodes=sn,
                pool=pool,
            )

    # Check 4-store vs 5-store at 1952/2016 lanes to prove when 5th in-cluster store node (082) prevents L3 eviction
    add_case(
        "【假设】6PP4(40卡,4存对照) ΔD+2.0ms ΔP+4% 名额26",
        kp=6,
        extra_d_ms=2.0,
        extra_p_pct=4.0,
        cap=26,
        lanes_grid=[1952, 2016],
        store_nodes=4,
        pool=6687104,
    )

    # Check CAP=27+5 on 40 GPUs when D is fast (+1.5 / +2.0 / +3.0 ms)
    add_case(
        "【假设】6PP4(40卡,5存) ΔD+1.5ms(SE+池6.69M) ΔP+2% 名额27",
        kp=6,
        extra_d_ms=1.5,
        extra_p_pct=2.0,
        cap=27,
        lanes_grid=[1952, 2016],
        store_nodes=5,
        pool=6687104,
    )
    add_case(
        "【假设】6PP4(40卡,5存) ΔD+2.0ms ΔP+4% 名额27",
        kp=6,
        extra_d_ms=2.0,
        extra_p_pct=4.0,
        cap=27,
        lanes_grid=[2016, 2080],
        store_nodes=5,
        pool=6687104,
    )
    add_case(
        "【假设】6PP4(40卡,5存) ΔD+3.0ms ΔP+4% 名额27",
        kp=6,
        extra_d_ms=3.0,
        extra_p_pct=4.0,
        cap=27,
        lanes_grid=[2016, 2080],
        store_nodes=5,
        pool=6687104,
    )

    # Group B: Ratio crossover check — 5 PP4 (36 GPUs), 7 PP4 (44 GPUs), 8 PP4 (48 GPUs)
    # 1) Can 5 PP4 (36 GPUs) win if P gets +4% while D stays at +0ms?
    add_case(
        "【假设】5PP4(36卡,4存) 底盘(+0ms) ΔP+4% 名额25",
        kp=5,
        extra_d_ms=0.0,
        extra_p_pct=4.0,
        cap=25,
        lanes_grid=[1600, 1664],
        store_nodes=4,
        pool=6529664,
    )
    # 2) When does 7 PP4 (44 GPUs, 5 stores) or 8 PP4 (48 GPUs, 6 nodes = 080/82/83/84/85/86, 5 stores) beat 6 PP4 (40 GPUs)?
    for extra_d, pool in [(1.5, 6687104), (2.0, 6687104), (3.0, 6687104)]:
        for extra_p in (0.0, 2.0):
            add_case(
                f"【假设】7PP4(44卡,5存) ΔD+{extra_d:.1f}ms ΔP+{extra_p:.0f}% 名额27",
                kp=7,
                extra_d_ms=extra_d,
                extra_p_pct=extra_p,
                cap=27,
                lanes_grid=[2112, 2176, 2240] if extra_d >= 2.0 else [2048, 2112],
                store_nodes=5,
                pool=pool,
            )
    add_case(
        "【假设】8PP4(48卡,6存) ΔD+3.0ms ΔP+0% 名额27",
        kp=8,
        extra_d_ms=3.0,
        extra_p_pct=0.0,
        cap=27,
        lanes_grid=[2240, 2304],
        store_nodes=6,
        pool=6687104,
    )
    add_case(
        "【假设】8PP4(48卡,6存) ΔD+3.0ms ΔP+2% 名额28",
        kp=8,
        extra_d_ms=3.0,
        extra_p_pct=2.0,
        cap=28,
        lanes_grid=[2304, 2368],
        store_nodes=6,
        pool=6687104,
    )
    return cases


def build_10ms_scout() -> list[dict]:
    """Build 10ms tier scout cases (SLA: TPOT p50 <= 10.50ms, pick gate <= 10.25ms, TTFT p90 <= 15.0s, P <= 0.90).
    Crucial physical boundary [G1]:
      - For b <= 13 (M <= 78 < 80), n2_dsawide (W) is INACTIVE (auto-fallback to standard block)! For b >= 14 (M >= 84 >= 80), W saves ~0.95 ms.
      - SE FP8 is OFF (b <= 22 has no gain).
      - D7 idxdec in b=6..14 has total KV << 5.0M (fits in 112MB L2), so only native+uniform saves ~0.25 ms.
      - D6F RDMA overlap saves ~1.75 ms host overhead across b=6..16; D5 (K + dsmall) saves ~(0.35 + 0.035*b) ms.
    """
    cases = []

    def newstack_d16_curve(opt_on: bool) -> list[tuple[int, float]]:
        pts = []
        for b, v in BASE["curve"]:
            if not opt_on:
                # fx2d baseline at low b: W only active at b >= 14
                sav = 0.95 if b >= 14 else 0.0
            else:
                # Current 12-02-05 stack at low b: OVL(~1.75ms) + D5(0.35 + 0.032*min(b,16)) + IDX_L2(~0.25ms) + W(0.95ms if b>=14 else 0)
                sav = (
                    1.75
                    + (0.35 + 0.032 * min(b, 16))
                    + 0.25
                    + (0.95 if b >= 14 else 0.0)
                )
            pts.append((b, round((v - sav) * 1.073, 3)))
        return pts

    def newstack_d8_curve(opt_on: bool) -> list[tuple[int, float]]:
        pts = []
        for b, v in NDK1:
            sav = (
                (1.70 + (0.35 + 0.032 * min(b, 16)) + 0.25 + (0.95 if b >= 14 else 0.0))
                if opt_on
                else (0.95 if b >= 14 else 0.0)
            )
            pts.append((b, round((v - sav) * 1.073, 3)))
        return pts

    def add_10ms(
        name: str,
        kind: str,
        kp: int,
        cap: int,
        xs: int,
        lanes_grid: list[int],
        opt_on: bool = True,
        chunk8k: bool = False,
        store_nodes: int = 3,
    ):
        p_gain = 0.0919 if chunk8k else 0.0499
        p_extra = 0.7 if chunk8k else 0.0
        l3_bytes = store_nodes * 3.2e12
        if kind == "DEP16":
            over = dict(
                BASE,
                wall=3600,
                ranks=16,
                gpus=16,
                pool=6529664,
                max_running_per_card=cap,
                curve=newstack_d16_curve(opt_on),
                p_scale=0.947 * (1.0 + p_gain),
                l3=dict(BASE["l3"], cap_bytes=l3_bytes, low=0.70),
            )
        elif kind == "DEP8":
            over = dict(
                BASE,
                wall=3600,
                ranks=8,
                gpus=8,
                pool=4613632,
                max_running_per_card=cap,
                curve=newstack_d8_curve(opt_on),
                alpha=0.90,
                p_scale=0.947 * (1.0 + p_gain),
                l3=dict(BASE["l3"], cap_bytes=l3_bytes, low=0.70),
            )
        elif kind == "2xDEP8":
            over = dict(
                BASE,
                wall=3600,
                ranks=8,
                engines=2,
                gpus=16,
                pool=4613632,
                max_running_per_card=cap,
                curve=newstack_d8_curve(opt_on),
                alpha=0.90,
                p_scale=0.947 * (1.0 + p_gain),
                l3=dict(BASE["l3"], cap_bytes=l3_bytes, low=0.70),
            )
        else:
            raise ValueError(kind)

        sw = dict(
            route=1,
            ca_th=8192,
            early_slot=1,
            extra=xs,
            hold=1 if opt_on else 0,
            p_extra=p_extra,
        )
        levers = dict(
            kind=kind,
            kp=kp,
            cap=cap,
            extra=xs,
            opt_on=opt_on,
            chunk=8192 if chunk8k else 4096,
            store_nodes=store_nodes,
            grid=lanes_grid,
        )
        cases.append(
            dict(
                name=name,
                cfg="configs/r8_10ms.json",
                kp=kp,
                over=over,
                sw=sw,
                levers=levers,
                grid=lanes_grid,
                max_p=0.90,
                max_tpot=10.25,  # strict pick gate (SLA is 10.50ms)
                max_ttft90=15.0,
            )
        )

    # 1. Baseline vs New-stack on 32 GPUs (DEP16 + 4 PP4, 4 full nodes) & 36 GPUs (DEP16 + 5 PP4) & 40 GPUs (DEP16 + 6 PP4)
    add_10ms(
        "10ms fx2d旧D基线 DEP16+4PP4(32卡,3存) cap11+8",
        "DEP16",
        4,
        11,
        8,
        [832, 896],
        opt_on=False,
        chunk8k=False,
        store_nodes=3,
    )
    add_10ms(
        "10ms fx2d旧D基线 DEP16+5PP4(36卡,4存) cap11+8",
        "DEP16",
        5,
        11,
        8,
        [1024, 1088],
        opt_on=False,
        chunk8k=False,
        store_nodes=4,
    )

    # 2. New-stack (D5+D6F+D7) across P:D ratios & CAPs
    # 2a) DEP16 + 3 PP4 (28 GPUs, 3 stores)
    add_10ms(
        "10ms 新栈 DEP16+3PP4(28卡,3存) CHUNK4k cap12+8",
        "DEP16",
        3,
        12,
        8,
        [640, 704],
        opt_on=True,
        chunk8k=False,
        store_nodes=3,
    )
    add_10ms(
        "10ms 新栈 DEP16+3PP4(28卡,3存) CHUNK8k cap12+8",
        "DEP16",
        3,
        12,
        8,
        [672, 736],
        opt_on=True,
        chunk8k=True,
        store_nodes=3,
    )

    # 2b) DEP16 + 4 PP4 (32 GPUs = 4 full nodes: 2D+2P, 3 stores)
    for cap in (11, 12, 13, 14):
        add_10ms(
            f"10ms 新栈 DEP16+4PP4(32卡,3存) CHUNK4k cap{cap}+8",
            "DEP16",
            4,
            cap,
            8,
            [864, 928],
            opt_on=True,
            chunk8k=False,
            store_nodes=3,
        )
    add_10ms(
        "10ms 新栈 DEP16+4PP4(32卡,3存) CHUNK8k cap13+8",
        "DEP16",
        4,
        13,
        8,
        [896, 960, 1024],
        opt_on=True,
        chunk8k=True,
        store_nodes=3,
    )
    add_10ms(
        "10ms 新栈 DEP16+4PP4(32卡,3存) CHUNK8k cap14+8",
        "DEP16",
        4,
        14,
        8,
        [896, 960, 1024],
        opt_on=True,
        chunk8k=True,
        store_nodes=3,
    )

    # 2c) DEP16 + 5 PP4 (36 GPUs, 4 stores)
    for cap, grid in [
        (11, [1088, 1152]),
        (12, [1088, 1152, 1216]),
        (13, [1152, 1216]),
        (14, [1152, 1216, 1280]),
    ]:
        add_10ms(
            f"10ms 新栈 DEP16+5PP4(36卡,4存) CHUNK4k cap{cap}+8",
            "DEP16",
            5,
            cap,
            8,
            grid,
            opt_on=True,
            chunk8k=False,
            store_nodes=4,
        )
    add_10ms(
        "10ms 新栈 DEP16+5PP4(36卡,4存) CHUNK8k cap13+8",
        "DEP16",
        5,
        13,
        8,
        [1152, 1216, 1280],
        opt_on=True,
        chunk8k=True,
        store_nodes=4,
    )
    add_10ms(
        "10ms 新栈 DEP16+5PP4(36卡,4存) CHUNK8k cap14+8",
        "DEP16",
        5,
        14,
        8,
        [1216, 1280],
        opt_on=True,
        chunk8k=True,
        store_nodes=4,
    )

    # 2d) DEP16 + 6 PP4 (40 GPUs = 5 full nodes: 2D+3P, 4 stores)
    for cap in (12, 13, 14):
        add_10ms(
            f"10ms 新栈 DEP16+6PP4(40卡,4存) CHUNK4k cap{cap}+8",
            "DEP16",
            6,
            cap,
            8,
            [1216, 1280, 1344],
            opt_on=True,
            chunk8k=False,
            store_nodes=4,
        )

    # 3. Single-node DEP8 & 2xDEP8 comparison (to prove why DEP16 beats DEP8 on 10ms!)
    add_10ms(
        "10ms 新栈 DEP8+2PP4(16卡,2存) CHUNK4k cap9+6",
        "DEP8",
        2,
        9,
        6,
        [384, 416],
        opt_on=True,
        chunk8k=False,
        store_nodes=2,
    )
    add_10ms(
        "10ms 新栈 DEP8+2PP4(16卡,2存) CHUNK4k cap10+6",
        "DEP8",
        2,
        10,
        6,
        [416, 448],
        opt_on=True,
        chunk8k=False,
        store_nodes=2,
    )
    add_10ms(
        "10ms 新栈 2xDEP8+4PP4(32卡,3存) CHUNK4k cap10+6",
        "2xDEP8",
        4,
        10,
        6,
        [832, 896],
        opt_on=True,
        chunk8k=False,
        store_nodes=3,
    )
    return cases


def run_suite(
    suite_name: str, cases: list[dict], out_json: str, out_txt: str, rule_desc: str
):
    tasks = []
    for idx, c in enumerate(cases):
        for lanes in c["grid"]:
            tasks.append(
                dict(
                    case_idx=idx,
                    name=c["name"],
                    cfg=c["cfg"],
                    kp=c["kp"],
                    lanes=lanes,
                    over=c["over"],
                    sw=c["sw"],
                    max_p=c["max_p"],
                    max_tpot=c["max_tpot"],
                    max_ttft90=c["max_ttft90"],
                )
            )
    t0 = time.time()
    print(
        f"[{suite_name}] Running {len(cases)} cases / {len(tasks)} points across 4 workers...",
        flush=True,
    )
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=4, maxtasksperchild=2) as pool:
        raw_out = pool.map(eval_point, tasks, chunksize=1)

    by_case: dict[int, list[dict]] = {i: [] for i in range(len(cases))}
    for item in raw_out:
        by_case[item["case_idx"]].append(item["pt"])

    results = []
    txt_lines = []
    for idx, c in enumerate(cases):
        rows = sorted(by_case[idx], key=lambda z: z["lanes"])
        good = [x for x in rows if x["ok"]]
        pick = max(good, key=lambda z: z["per_gpu"]) if good else None
        cap = c["over"]["max_running_per_card"]
        gpus = rows[0]["gpus"] if rows else (16 + 4 * c["kp"])
        results.append(
            dict(
                name=c["name"],
                levers=c["levers"],
                gpus=gpus,
                pick=pick,
                scan=rows,
            )
        )
        for x in rows:
            fe = x["l3_first_eviction"][0] if x.get("l3_first_eviction") else None
            txt_lines.append(
                "  %-52s %2d卡 %5d路：%6.2f /GPU  TPOT %5.2f(p90 %5.2f)  首p90 %5.2f  P %.3f  每卡 %5.2f/%2d  池p90 %.3f  存储末 %5.1f%%  淘汰 %s  %s"
                % (
                    c["name"],
                    gpus,
                    x["lanes"],
                    x["per_gpu"],
                    x["tpot_p50"],
                    x["tpot_p90"],
                    x["ttft_p90"],
                    x["p_util"],
                    x["per_card"],
                    cap,
                    x.get("pool_use_p90", 0.0),
                    100.0 * x["l3_end_vs_line"],
                    "无" if fe is None else f"{fe:.0f}s",
                    "过" if x["ok"] else "不过",
                )
            )

    elapsed = round(time.time() - t0, 1)
    json.dump(
        dict(
            at=time.strftime("%Y-%m-%d %H:%M"),
            elapsed_s=elapsed,
            rule=rule_desc,
            results=results,
        ),
        open(out_json, "w", encoding="utf-8"),
        indent=1,
        ensure_ascii=False,
    )
    open(out_txt, "w", encoding="utf-8").write("\n".join(txt_lines) + "\n")
    print(f"[{suite_name}] Done in {elapsed}s -> {out_txt}", flush=True)


if __name__ == "__main__":
    c15 = build_15ms_next_wave()
    run_suite(
        "r9_next_wave_15ms",
        c15,
        os.path.join(HERE, "r9_next_wave.json"),
        os.path.join(HERE, "r9_next_wave.txt"),
        "P <= 0.90, 首 token p90 <= 15 s, TPOT p50 <= 15.4 ms, 0 Evict, CAP+XS=32",
    )
    c10 = build_10ms_scout()
    run_suite(
        "r9_10ms_scout",
        c10,
        os.path.join(HERE, "r9_10ms_scout.json"),
        os.path.join(HERE, "r9_10ms_scout.txt"),
        "10ms 档选点线: P <= 0.90, 首 token p90 <= 15 s (SLA 20s), TPOT p50 <= 10.25 ms (SLA 10.50ms), 0 Evict",
    )
