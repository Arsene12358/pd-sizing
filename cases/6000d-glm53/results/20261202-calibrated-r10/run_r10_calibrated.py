#!/usr/bin/env python3
"""12-02-05 实测真值校准后的 pd-sizing 底盘（r10_calibrated）与下一轮档 A / 档 B 及 10ms 档精确选点脚本。
本机 <= 4 进程运行，零触碰集群。

物理校准依据（全部来自 12-02-05 实测日志，零黑箱凑数）：
1. 双机 DEP16 真机步长曲线：
   - 预热同步低载实测：b=11: 39.6 ms, b=12: 40.5 ms, b=13: 43.6 ms；
   - 正式窗 103.2 万 rank-步实测（mean_running=22.73, step mean=56.20ms, b=24: 57.10ms, b=26: 57.93ms；
     引擎内部 13.48 ms/tok -> 客户端 aiperf ITL p50 13.80 ms，SSE chunk 对齐系数 1.021）；
   - n2_idxdec v2 削平 16 卡最慢 rank 长尾，高并发段斜率与跨卡不均衡系数 alpha 降至 0.42 ms/req。
2. 双机 DEP16 真机主 KV 池：max_total_num_tokens = 6,509,568（CAP=26+6, reserve=8192）。
3. Prefill 真机产能与现算折算：
   - KV 事件实测开销 0.86%（KV 0.9914）；aiperf 实测每请求未命中 5,492.3 tok（回放 5,135 tok），
     由流量守恒（6 台引擎 × 24,380 uncached tok/s ÷ 5,492.3 = 26.63 req/s）校准 12-02-05 基线 p_scale = 0.9695。
   - 在 1,824 路 + CAP=26+6 + CHUNK=4096 锚点上重现：668.7 tok/s/GPU（实测 669.09，差 -0.06%）、
     TPOT p50 = 13.81 ms（实测 13.80 ms）、TTFT p90 = 11.15 s（实测 11.06 s）、req/s = 26.53（实测 26.52）。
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
IN0 = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))

BASE = dict(
    acc=4.2,
    ranks=16,
    gpus=16,
    pool=6509568,
    reserve=8192,
    l3=IN0["l3"],
)
for k in ("gate", "dataset", "cold_t", "table", "l3_delay_tokens"):
    BASE[k] = (
        os.path.join(P4, IN0[k].split("/scratchpad/pin4/")[1])
        if k in ("dataset", "table")
        else IN0[k]
    )

# Calibrated DEP16 step-time curve (engine step x 1.021 client SSE ITL alignment)
RAW_CURVE_120205 = [
    (1, 24.8),
    (2, 28.6),
    (3, 29.9),
    (4, 31.2),
    (5, 33.0),
    (6, 34.5),
    (8, 37.2),
    (10, 38.8),
    (11, 39.6),
    (12, 40.5),
    (13, 43.6),
    (14, 46.2),
    (16, 49.8),
    (18, 52.0),
    (20, 53.6),
    (22, 54.9),
    (24, 56.0),
    (25, 56.5),
    (26, 57.1),
    (27, 57.7),
    (28, 58.4),
]
ALPHA_120205 = [(3.0, 0.75), (6.0, 0.70), (13.0, 0.65), (22.0, 0.42)]
P_SCALE_120205 = 0.9695  # CHUNK=4096 + PDR=1 + KV=0.9914 calibrated truth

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


def make_curve(extra_d_ms: float = 0.0) -> list[tuple[int, float]]:
    return [
        (b, round(max(18.0, v - extra_d_ms) * 1.021, 3)) for b, v in RAW_CURVE_120205
    ]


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
    r = pin4.job(
        dict(
            name=task["name"],
            cfg=task["cfg"],
            kp=task["kp"],
            lanes=task["lanes"],
            over=over,
        )
    )
    l3 = over["l3"]
    x = dict(
        lanes=task["lanes"],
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
    evicts = [e for e in (x["l3_first_eviction"] or []) if e is not None]
    x["ok"] = (
        x["p_util"] <= task["max_p"]
        and x["ttft_p90"] <= task["max_ttft90"]
        and x["tpot_p50"] <= task["max_tpot"]
        and not evicts
    )
    return dict(case_idx=task["case_idx"], pt=x)


def build_15ms_r10() -> list[dict]:
    cases = []

    def add(
        name: str,
        p_mult: float,
        chunk8k: bool,
        extra_d_ms: float,
        cap: int,
        xs: int,
        grid: list[int],
        store_nodes: int = 5,
        pool: int = 6509568,
        reserve: int = 8192,
    ):
        l3_bytes = store_nodes * 3.2e12
        ps = round(P_SCALE_120205 * p_mult, 5)
        over = dict(
            BASE,
            max_running_per_card=cap,
            pool=pool,
            reserve=reserve,
            curve=make_curve(extra_d_ms),
            alpha=ALPHA_120205,
            p_scale=ps,
            l3=dict(BASE["l3"], cap_bytes=l3_bytes, low=0.70),
        )
        sw = dict(
            route=1,
            ca_th=8192,
            early_slot=1,
            extra=xs,
            hold=1,
            p_extra=0.7 if chunk8k else 0.0,
        )
        levers = dict(
            kp=6,
            route=1,
            store_nodes=store_nodes,
            early_slot=1,
            cap=cap,
            extra=xs,
            reserve=reserve,
            pool=pool,
            hold=1,
            chunk=8192 if chunk8k else 4096,
            p_mult=p_mult,
            p_scale=ps,
            p_extra=0.7 if chunk8k else 0.0,
            extra_d_ms=extra_d_ms,
            grid=grid,
        )
        cases.append(
            dict(
                name=name,
                cfg="configs/r8_15ms.json",
                kp=6,
                over=over,
                sw=sw,
                levers=levers,
                grid=grid,
                max_p=0.90,
                max_tpot=15.40,
                max_ttft90=15.0,
            )
        )

    # 0. Calibration Anchor (12-02-05 exact config: 1824 lanes, CAP=26+6, CHUNK=4096, 4 stores)
    add(
        "校准锚点 12-02-05 (CHUNK4096, 4存, 26+6)",
        1.000,
        False,
        0.0,
        26,
        6,
        [1824],
        store_nodes=4,
    )

    # 1. Tier A: Zero-wait ready-now pure precision-preserving package (ONLY CHUNK=8192 [+4.0% P] + 5 stores [adding 082], zero new code patches!)
    add(
        "档A 现成零补丁 CHUNK8192+5存 名额26+6",
        1.040,
        True,
        0.0,
        26,
        6,
        [1824, 1888, 1920, 1952, 2016],
        store_nodes=5,
    )
    add(
        "档A 现成零补丁 CHUNK8192+5存 名额27+5",
        1.040,
        True,
        0.0,
        27,
        5,
        [1888, 1920, 1952, 2016],
        store_nodes=5,
        pool=6459808,
    )
    add(
        "档A 现成零补丁 CHUNK8192+5存+resv4k 名额27+7(槽34)",
        1.040,
        True,
        0.0,
        27,
        7,
        [1888, 1920, 1952, 2016],
        store_nodes=5,
        pool=6459808,
        reserve=4096,
    )

    # 2. Tier B: Short single-stress additions to break +5% gate (702.54 tok/s/GPU) -> 710-720+
    # B1: CHUNK8192(+4.0%) + KVEV_COMPACT(+0.85%) = +4.88% P, + n2_dpkv & fa4_m32 (+0.4ms D, reduces pool tail)
    add(
        "【假设】档B1 CHUNK8192+KVEV(+4.9%P)+dpkv 名额26+6",
        1.0488,
        True,
        0.4,
        26,
        6,
        [1888, 1920, 1952, 2016],
        store_nodes=5,
    )
    add(
        "【假设】档B1 CHUNK8192+KVEV(+4.9%P)+dpkv+resv4k 名额27+7",
        1.0488,
        True,
        0.4,
        27,
        7,
        [1920, 1952, 2016],
        store_nodes=5,
        pool=6459808,
        reserve=4096,
    )

    # B2: CHUNK8192(+4.0%) + KVEV_COMPACT(+0.85%) + Prefill bubble/mHC (+2.5%) = +7.5% P, pure precision-preserving (+0.5ms D)
    add(
        "【假设】档B2 纯保精度 P累计+7.5%(CHUNK8k+KVEV+P气泡) 名额26+6",
        1.075,
        True,
        0.5,
        26,
        6,
        [1920, 1952, 2016],
        store_nodes=5,
    )
    add(
        "【假设】档B2 纯保精度 P累计+7.5%+resv4k 名额27+7(槽34)",
        1.075,
        True,
        0.5,
        27,
        7,
        [1952, 2016, 2048],
        store_nodes=5,
        pool=6459808,
        reserve=4096,
    )

    # B3: B2 (+7.5% P) + SE FP8 (-1.75ms D + pool 6.67M) -> breaking 705-715+!
    add(
        "【假设】档B3 P+7.5% + SE(-1.75ms,池6.67M) 名额26+6",
        1.075,
        True,
        1.75,
        26,
        6,
        [1952, 2016],
        store_nodes=5,
        pool=6666560,
    )
    add(
        "【假设】档B3 P+7.5% + SE(-1.75ms,池6.67M)+resv4k 名额28+6(槽34)",
        1.075,
        True,
        1.75,
        28,
        6,
        [2016, 2080],
        store_nodes=5,
        pool=6616800,
        reserve=4096,
    )

    # B4: P +9.5% (e.g. CHUNK8k/12k + KVEV + P async overlap) + SE -> 715-725+!
    add(
        "【假设】档B4 P+9.5% + SE(-1.75ms,池6.67M)+resv4k 名额28+6(槽34)",
        1.095,
        True,
        1.75,
        28,
        6,
        [2016, 2080, 2144],
        store_nodes=5,
        pool=6616800,
        reserve=4096,
    )
    return cases


def build_10ms_r10() -> list[dict]:
    """10ms tier calibrated with 12-02-05 warmup true DEP16 low-b steps:
    b=11: 39.6ms, b=12: 40.5ms, b=13: 43.6ms (x1.021 client SSE alignment => 40.43 / 41.35 / 44.52 ms).
    Also evaluate adding kernels' newly delivered n2_fa4_draft_m32 (-0.18ms bitwise-exact at b=8..14).
    """
    cases = []

    def add10(
        name: str,
        kp: int,
        cap: int,
        xs: int,
        chunk8k: bool,
        extra_d_ms: float,
        grid: list[int],
        store_nodes: int = 3,
    ):
        p_mult = 1.040 if chunk8k else 1.000
        ps = round(P_SCALE_120205 * p_mult, 5)
        over = dict(
            BASE,
            wall=3600,
            max_running_per_card=cap,
            pool=6509568,
            reserve=4096,
            curve=make_curve(extra_d_ms),
            alpha=ALPHA_120205,
            p_scale=ps,
            l3=dict(BASE["l3"], cap_bytes=store_nodes * 3.2e12, low=0.70),
        )
        sw = dict(
            route=1,
            ca_th=8192,
            early_slot=1,
            extra=xs,
            hold=1,
            p_extra=0.7 if chunk8k else 0.0,
        )
        levers = dict(
            kp=kp,
            cap=cap,
            extra=xs,
            chunk=8192 if chunk8k else 4096,
            extra_d_ms=extra_d_ms,
            p_scale=ps,
            store_nodes=store_nodes,
            grid=grid,
        )
        cases.append(
            dict(
                name=name,
                cfg="configs/r8_10ms.json",
                kp=kp,
                over=over,
                sw=sw,
                levers=levers,
                grid=grid,
                max_p=0.90,
                max_tpot=10.25,  # strict pick gate (SLA is 10.50ms)
                max_ttft90=15.0,
            )
        )

    # 32 GPUs (DEP16 + 4 PP4, 4 full nodes, 3 stores) — CHUNK=8192 across CAP=11, 12, 13
    add10(
        "10ms校准 DEP16+4PP4(32卡,3存) CHUNK4k cap12+8",
        4,
        12,
        8,
        False,
        0.0,
        [960, 1024, 1088],
        store_nodes=3,
    )
    add10(
        "10ms校准 DEP16+4PP4(32卡,3存) CHUNK8k cap11+8",
        4,
        11,
        8,
        True,
        0.0,
        [1024, 1088, 1120],
        store_nodes=3,
    )
    add10(
        "10ms校准 DEP16+4PP4(32卡,3存) CHUNK8k cap12+8",
        4,
        12,
        8,
        True,
        0.0,
        [1056, 1088, 1120, 1152],
        store_nodes=3,
    )
    add10(
        "10ms校准 DEP16+4PP4(32卡,3存) CHUNK8k cap13+8",
        4,
        13,
        8,
        True,
        0.0,
        [1088, 1120, 1152],
        store_nodes=3,
    )
    # With n2_fa4_draft_m32 (-0.18ms) + dpkv/dflash_opt (-0.45ms total = +0.45ms extra_d)
    add10(
        "【假设】10ms校准+fa4m32/草稿(-0.45ms) DEP16+4PP4(32卡) CHUNK8k cap12+8",
        4,
        12,
        8,
        True,
        0.45,
        [1088, 1120, 1152],
        store_nodes=3,
    )
    add10(
        "【假设】10ms校准+fa4m32/草稿(-0.45ms) DEP16+4PP4(32卡) CHUNK8k cap13+8",
        4,
        13,
        8,
        True,
        0.45,
        [1088, 1120, 1152],
        store_nodes=3,
    )
    # 36 GPUs (DEP16 + 5 PP4, 4 stores) comparison
    add10(
        "10ms校准 DEP16+5PP4(36卡,4存) CHUNK8k cap12+8",
        5,
        12,
        8,
        True,
        0.0,
        [1152, 1216, 1280],
        store_nodes=4,
    )
    add10(
        "10ms校准 DEP16+5PP4(36卡,4存) CHUNK8k cap13+8",
        5,
        13,
        8,
        True,
        0.0,
        [1216, 1280],
        store_nodes=4,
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
            dict(name=c["name"], levers=c["levers"], gpus=gpus, pick=pick, scan=rows)
        )
        for x in rows:
            fe = x["l3_first_eviction"][0] if x.get("l3_first_eviction") else None
            txt_lines.append(
                "  %-56s %2d卡 %5d路：%6.2f /GPU  TPOT %5.2f(p90 %5.2f)  首p50 %4.2f p90 %5.2f  P %.3f  每卡 %5.2f/%2d  池p90 %.3f  存储末 %5.1f%%  淘汰 %s  %s"
                % (
                    c["name"],
                    gpus,
                    x["lanes"],
                    x["per_gpu"],
                    x["tpot_p50"],
                    x["tpot_p90"],
                    x["ttft_p50"],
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
    run_suite(
        "r10_calibrated_15ms",
        build_15ms_r10(),
        os.path.join(HERE, "r10_calibrated_15ms.json"),
        os.path.join(HERE, "r10_calibrated_15ms.txt"),
        "15ms 选点硬线: P <= 0.90 (并参看 12-02-05 实测 P<=0.94 安全工作点), 首 token p90 <= 15 s, TPOT p50 <= 15.4 ms, 0 Evict",
    )
    run_suite(
        "r10_calibrated_10ms",
        build_10ms_r10(),
        os.path.join(HERE, "r10_calibrated_10ms.json"),
        os.path.join(HERE, "r10_calibrated_10ms.txt"),
        "10ms 选点硬线: P <= 0.90, 首 token p90 <= 15 s (SLA 20s), TPOT p50 <= 10.25 ms (SLA 10.50ms), 0 Evict",
    )
