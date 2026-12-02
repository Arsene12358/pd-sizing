#!/usr/bin/env python3
"""下午 079 自治流水线零拟合正式选点器（vNext Zero-Fit Selector）。

严格遵守零经验缩放铁律：
1. P 侧直读受控单压合成表 `inputs/ptable_ck8_pdr_single_stress.json`（无缩放）；
2. D 侧直读受控单压合成曲线 `inputs/dcurve_dsef{0,1}_single_stress.json`（无缩放）；
3. 缓存与路由侧启用 `code/vnext_zerofit/replay_agentx.py` 五条源码确定性物理规则（R1–R5：
   FREE_DROPS_HOST=True, KV_CAP=42914304, PEngine.chunk=8192, init_turn_0 边界, 256 网格余数期望），零拟合参数；
4. 全程保持标准槽位 CAP + XS == 32、early_slot == 1、5 台分母内存储 16.0 TB。
"""

from __future__ import annotations

import bisect
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
VNEXT_DIR = HERE.parents[1] / "code" / "vnext_zerofit"
P4 = Path.home() / "toklin-work" / "pdsize_pin4"

os.environ["PIN4_RA_DIR"] = str(VNEXT_DIR)
sys.path.insert(0, str(P4))
sys.path.insert(0, os.path.abspath("code/pdsize"))

import pin4  # noqa: E402
import sizing  # noqa: E402

RA = pin4.RA
assert Path(RA.__file__).resolve().parent == VNEXT_DIR, RA.__file__

HOST_KV_TOKENS = 42914304
STORE_BYTES_5NODE = 5 * 3200000000000
DELAY_TOKENS = 2000000

PTABLE_PATH = str(HERE / "inputs" / "ptable_ck8_pdr_single_stress.json")
DCURVE_DSEF0 = json.loads(
    (HERE / "inputs" / "dcurve_dsef0_single_stress.json").read_text(encoding="utf-8")
)
DCURVE_DSEF1 = json.loads(
    (HERE / "inputs" / "dcurve_dsef1_single_stress.json").read_text(encoding="utf-8")
)
DATASET_KT = str(P4 / "kt" / "weka_chains_ckpt8_hsplit_kt.json")

SW: dict = {}
LAST: dict = {}
_orig_run = sizing.run


def patched_run(job, keep=False):
    sizing.CFG["prefill"]["chunk"] = 8192
    RA.CACHE_AWARE_TH = 8192
    RA.STORE_LATEST_ONLY = False
    RA.CLIENT_LAG = 0.0
    RA.WRITE_ON_FREE = False
    RA.FREE_DROPS_HOST = True
    RA.EARLY_SLOT = True
    RA.EARLY_SLOT_EXTRA = int(SW["xs"])
    RA.OVL_HOLD_STEP = True
    RA.P_EXTRA_LAT = float(SW["p_extra"])
    out = _orig_run(job, keep=keep)
    if keep:
        LAST["res"] = out[1]
    return out


sizing.run = patched_run


def store_stats(res, cap_bytes: float, high: float) -> dict:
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
            cfg="configs/r8_15ms.json",
            kp=6,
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
    evicts = [e for e in (x["l3_first_eviction"] or []) if e is not None]
    x["ok"] = (
        x["p_util"] <= 0.90
        and x["ttft_p90"] <= 15.0
        and x["tpot_p50"] <= 15.40
        and not evicts
    )
    return dict(case_idx=task["case_idx"], pt=x)


def build_cases() -> list[dict]:
    cases = []

    def add_case(name: str, dsef: int, acc_val: float, cap: int, grid: list[int]):
        xs = 32 - cap
        dspec = DCURVE_DSEF1 if dsef == 1 else DCURVE_DSEF0
        pool = int(dspec["pool_cap26"] - (cap - 26) * dspec["slot_tokens"])
        over = dict(
            acc=acc_val,
            ranks=16,
            gpus=16,
            pool=pool,
            reserve=8192,
            max_running_per_card=cap,
            curve=dspec["curve"],
            alpha=dspec["alpha"],
            table=PTABLE_PATH,
            host_kv=HOST_KV_TOKENS,
            gate=True,
            cold_t=True,
            dataset=DATASET_KT,
            l3_delay_tokens=DELAY_TOKENS,
            l3=dict(
                prefill_bytes=0.0,
                cap_bytes=float(STORE_BYTES_5NODE),
                high=0.90,
                low=0.70,
            ),
        )
        # Note: PEngine.chunk=8192 already models intra-forward batching; p_extra=0.0 avoids double-counting!
        sw = dict(xs=xs, p_extra=0.0)
        levers = dict(
            dsef=dsef,
            acc=acc_val,
            kp=6,
            route=1,
            chunk=8192,
            store_nodes=5,
            early_slot=1,
            cap=cap,
            extra=xs,
            reserve=8192,
            pool=pool,
            hold=1,
            grid=grid,
        )
        cases.append(dict(name=name, over=over, sw=sw, levers=levers, grid=grid))

    # 1. DSEF=1 across ACCSEF grid: 4.12, 4.14, 4.16, 4.18, 4.20, 4.22
    for acc_v in (4.12, 4.14, 4.16, 4.18, 4.20, 4.22):
        add_case(
            f"DSEF=1 ACCSEF={acc_v:.2f} CHUNK8192 5存 名额26+6",
            1,
            acc_v,
            26,
            [1888, 1920, 1952, 1984],
        )
    for acc_v in (4.18, 4.20):
        add_case(
            f"DSEF=1 ACCSEF={acc_v:.2f} CHUNK8192 5存 名额27+5",
            1,
            acc_v,
            27,
            [1920, 1952, 1984],
        )

    # 2. Fallback DSEF=0, ACC=4.20 + CHUNK=8192 + 5-node store
    add_case(
        "FALLBACK DSEF=0 ACC=4.20 CHUNK8192 5存 名额26+6",
        0,
        4.20,
        26,
        [1856, 1888, 1920, 1952],
    )
    return cases


def main() -> int:
    cases = build_cases()
    tasks = []
    for idx, c in enumerate(cases):
        for lanes in c["grid"]:
            tasks.append(
                dict(
                    case_idx=idx,
                    name=c["name"],
                    lanes=lanes,
                    over=c["over"],
                    sw=c["sw"],
                )
            )

    t0 = time.time()
    print(
        f"[vnext_zerofit] Running {len(cases)} cases / {len(tasks)} points across 4 workers...",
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
    best_by_acc: dict[str, tuple[dict, dict]] = {}
    fallback_best: tuple[dict, dict] | None = None

    for idx, c in enumerate(cases):
        rows = sorted(by_case[idx], key=lambda z: z["lanes"])
        good = [x for x in rows if x["ok"]]
        pick = max(good, key=lambda z: z["per_gpu"]) if good else None
        lv = c["levers"]
        results.append(dict(name=c["name"], levers=lv, gpus=40, pick=pick, scan=rows))

        if pick is not None:
            if lv["dsef"] == 1:
                akey = f"{lv['acc']:.2f}"
                if (
                    akey not in best_by_acc
                    or pick["per_gpu"] > best_by_acc[akey][1]["per_gpu"]
                ):
                    best_by_acc[akey] = (lv, pick)
            else:
                if (
                    fallback_best is None
                    or pick["per_gpu"] > fallback_best[1]["per_gpu"]
                ):
                    fallback_best = (lv, pick)

        for x in rows:
            fe = x["l3_first_eviction"][0] if x.get("l3_first_eviction") else None
            txt_lines.append(
                "  %-48s %4d路：%6.2f /GPU  TPOT %5.2f(p90 %5.2f)  首p50 %4.2f p90 %5.2f  P %.3f  每卡 %5.2f/%2d  现算 %5.0f  池p90 %.3f  存储末 %4.1f%%  淘汰 %s  %s"
                % (
                    c["name"],
                    x["lanes"],
                    x["per_gpu"],
                    x["tpot_p50"],
                    x["tpot_p90"],
                    x["ttft_p50"],
                    x["ttft_p90"],
                    x["p_util"],
                    x["per_card"],
                    lv["cap"],
                    x["uncached"],
                    x.get("pool_use_p90", 0.0),
                    100.0 * x["l3_end_vs_line"],
                    "无" if fe is None else f"{fe:.0f}s",
                    "过" if x["ok"] else "不过",
                )
            )

    elapsed = round(time.time() - t0, 1)
    replay_doc = dict(
        at=time.strftime("%Y-%m-%d %H:%M"),
        出处="零经验缩放 vNext 正式选点：100% 独立前置单压输入 (ptable_ck8_pdr_single_stress + dcurve_dsef0/1_single_stress, 零缩放) + kvcache R1-R5 确定性物理回放规则",
        elapsed_s=elapsed,
        rule="P <= 0.90, 首 token p90 <= 15.0 s, TPOT p50 <= 15.40 ms, 0 Evict, CAP + XS == 32, early_slot == 1",
        results=results,
    )
    (HERE / "r11_afternoon_zerofit.json").write_text(
        json.dumps(replay_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (HERE / "r11_afternoon_zerofit.txt").write_text(
        "\n".join(txt_lines) + "\n", encoding="utf-8"
    )

    # Build machine-readable afternoon_lookup.json for 079 autonomous chain
    dsef1_table = {}
    for akey in sorted(best_by_acc.keys()):
        lv, pk = best_by_acc[akey]
        dsef1_table[akey] = dict(
            dsef=1,
            accsef=akey,
            acc=akey,
            lanes=int(pk["lanes"]),
            cap=int(lv["cap"]),
            xs=int(lv["extra"]),
            res=int(lv["reserve"]),
            pck=1,
            chunk=8192,
            store_nodes=5,
            mcn="80 86 84 83 82",
            pred_per_gpu=round(float(pk["per_gpu"]), 2),
            pred_tpot_p50=round(float(pk["tpot_p50"]), 2),
            pred_ttft_p90=round(float(pk["ttft_p90"]), 2),
            pred_p_util=round(float(pk["p_util"]), 3),
            pred_uncached=round(float(pk["uncached"]), 1),
            pred_l3_end_pct=round(float(pk["l3_end_vs_line"]) * 100.0, 1),
            launch_ok_692=bool(float(pk["per_gpu"]) >= 692.0),
        )

    fb_entry = None
    if fallback_best is not None:
        lv, pk = fallback_best
        fb_entry = dict(
            dsef=0,
            accsef="",
            acc="4.20",
            lanes=int(pk["lanes"]),
            cap=int(lv["cap"]),
            xs=int(lv["extra"]),
            res=int(lv["reserve"]),
            pck=1,
            chunk=8192,
            store_nodes=5,
            mcn="80 86 84 83 82",
            pred_per_gpu=round(float(pk["per_gpu"]), 2),
            pred_tpot_p50=round(float(pk["tpot_p50"]), 2),
            pred_ttft_p90=round(float(pk["ttft_p90"]), 2),
            pred_p_util=round(float(pk["p_util"]), 3),
            pred_uncached=round(float(pk["uncached"]), 1),
            pred_l3_end_pct=round(float(pk["l3_end_vs_line"]) * 100.0, 1),
            launch_ok_692=bool(float(pk["per_gpu"]) >= 692.0),
        )

    lookup_doc = dict(
        schema_version="1.0",
        generated_at=time.strftime("%Y-%m-%d %H:%M"),
        model_version="vNext-zerofit-R1-R5-unscaled",
        min_launch_gate_tok_s_per_gpu=692.0,
        interpolation_rule="floor measured ACCSEF to nearest grid key in dsef1_by_accsef (if ACCSEF > 4.22 clamp to 4.22; if ACCSEF < 4.12 or sb_fast_cal fails, use fallback_dsef0)",
        dsef1_by_accsef=dsef1_table,
        fallback_dsef0=fb_entry,
    )
    (HERE / "afternoon_lookup.json").write_text(
        json.dumps(lookup_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[vnext_zerofit] Done in {elapsed}s -> afternoon_lookup.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
