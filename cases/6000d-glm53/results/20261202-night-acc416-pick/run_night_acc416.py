#!/usr/bin/env python3
"""夜间 19:25+ 15ms 档零拟合（vNext R1-R5）候选选点器（正式锁定 ACCSEF = 4.16）。

严格遵循红队 msg_0065 核准定案：
1. 开启共享专家 FP8（DSEF=1）时，固定黄金接受长度正式锁定同栈 SPEED-Bench 四遍直测值 ACCSEF = 4.16（严禁填 4.20）；
2. n2_dpkv v2 纯步长收益仅 -0.02 ms/步，未过受控 dchurn 实机单压前按 0.00 ms 记账（严禁按 -1.0 ms 计入）；
3. 100% 独立前置单压输入表 + code/vnext_zerofit/replay_agentx.py 五条源码确定性规则（R1-R5），零经验缩放；
4. 区分：① 零新单压立即可跑正式臂（CHUNK=8192 + 5存 + DSEF=1 ACC=4.16）；② 叠加 KVEV_COMPACT（+0.85% / +0.95% P）待 P 单压转正的【假设】敏感度臂。
"""

from __future__ import annotations

import bisect
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
INPUTS_DIR = HERE / "inputs"
PREV_INPUTS = HERE.parent / "20261202-afternoon-zerofit-pick" / "inputs"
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
DATASET_KT = str(P4 / "kt" / "weka_chains_ckpt8_hsplit_kt.json")


def prepare_single_stress_inputs() -> None:
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in (
        "ptable_ck8_pdr_single_stress.json",
        "dcurve_dsef0_single_stress.json",
        "dcurve_dsef1_single_stress.json",
    ):
        dst = INPUTS_DIR / fname
        if not dst.is_file():
            shutil.copyfile(PREV_INPUTS / fname, dst)

    base_pt = json.loads(
        (INPUTS_DIR / "ptable_ck8_pdr_single_stress.json").read_text(encoding="utf-8")
    )
    for tag, gain_pct in (("kvev085", 0.85), ("kvev095", 0.95)):
        mult = 1.0 + gain_pct / 100.0
        hypo_pt = dict(
            source=f"Hypothetical single-stress sensitivity: ptable_ck8_pdr_single_stress * (1 + {gain_pct:.2f}% KVEV_COMPACT pending P single-stress ABBA)",
            decode_attached=True,
            gpus_per_engine=4,
            tps_sat=round(base_pt["tps_sat"] * mult, 3),
            saturation_confirmed=True,
            handover_levels=base_pt["handover_levels"],
            handover_s=base_pt["handover_s"],
            levels=[[c, round(v * mult, 3)] for c, v in base_pt["levels"]],
            points=[
                dict(
                    p,
                    uncached_tok_s_per_engine=round(
                        p["uncached_tok_s_per_engine"] * mult, 3
                    ),
                )
                for p in base_pt["points"]
            ],
        )
        (INPUTS_DIR / f"ptable_ck8_pdr_{tag}_hypo.json").write_text(
            json.dumps(hypo_pt, indent=2) + "\n", encoding="utf-8"
        )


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
    RA.P_EXTRA_LAT = 0.0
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
    # Primary zero-fit regime (aligned with 12-02-05 measured compliant anchor P_util=0.955, TTFT90<=13.0s)
    x["ok_zerofit_anchor"] = (
        x["p_util"] <= 0.958
        and x["ttft_p90"] <= 13.0
        and x["tpot_p50"] <= 15.40
        and not evicts
    )
    x["ok"] = (
        x["p_util"] <= 0.90
        and x["ttft_p90"] <= 15.0
        and x["tpot_p50"] <= 15.40
        and not evicts
    )
    return dict(case_idx=task["case_idx"], pt=x)


def build_cases() -> list[dict]:
    d0 = json.loads(
        (INPUTS_DIR / "dcurve_dsef0_single_stress.json").read_text(encoding="utf-8")
    )
    d1 = json.loads(
        (INPUTS_DIR / "dcurve_dsef1_single_stress.json").read_text(encoding="utf-8")
    )
    pt_now = str(INPUTS_DIR / "ptable_ck8_pdr_single_stress.json")
    pt_kv085 = str(INPUTS_DIR / "ptable_ck8_pdr_kvev085_hypo.json")
    pt_kv095 = str(INPUTS_DIR / "ptable_ck8_pdr_kvev095_hypo.json")

    cases = []

    def add_case(
        name: str,
        dsef: int,
        acc_val: float,
        cap: int,
        ptable_file: str,
        kvev_pct: float,
        grid: list[int],
    ):
        xs = 32 - cap
        dspec = d1 if dsef == 1 else d0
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
            table=ptable_file,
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
        sw = dict(xs=xs)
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
            dpkv_step_ms=0.0,
            kvev_compact_gain_pct=kvev_pct,
            grid=grid,
        )
        cases.append(dict(name=name, over=over, sw=sw, levers=levers, grid=grid))

    # Arm 1 (Ready-Now, ZERO new single-stress needed): CHUNK=8192 + 5 stores + DSEF=1 (locked ACCSEF=4.16)
    add_case(
        "夜间臂1 立即可跑 DSEF=1(ACC=4.16) CHUNK8192 5存 名额26+6",
        1,
        4.16,
        26,
        pt_now,
        0.0,
        [1760, 1888, 1920, 1936, 1952, 1968, 1984],
    )
    add_case(
        "夜间臂1b 立即可跑 DSEF=1(ACC=4.16) CHUNK8192 5存 名额27+5",
        1,
        4.16,
        27,
        pt_now,
        0.0,
        [1760, 1920, 1936, 1952, 1968],
    )

    # Arm 2 (Hypothetical sensitivity pending P single-stress ABBA): + KVEV_COMPACT (+0.85% / +0.95% P) + DSEF=1 (ACCSEF=4.16)
    add_case(
        "【假设】夜间臂2a 叠KVEV_COMPACT(+0.85%P) DSEF=1(ACC=4.16) 名额26+6",
        1,
        4.16,
        26,
        pt_kv085,
        0.85,
        [1760, 1920, 1936, 1952, 1968, 1984, 2000],
    )
    add_case(
        "【假设】夜间臂2b 叠KVEV_COMPACT(+0.85%P) DSEF=1(ACC=4.16) 名额27+5",
        1,
        4.16,
        27,
        pt_kv085,
        0.85,
        [1760, 1936, 1952, 1968, 1984],
    )
    add_case(
        "【假设】夜间臂2c 叠KVEV_COMPACT(+0.95%P上限) DSEF=1(ACC=4.16) 名额26+6",
        1,
        4.16,
        26,
        pt_kv095,
        0.95,
        [1952, 1968, 1984, 2000],
    )

    # Arm 3 (Pure precision-preserving + KVEV_COMPACT sensitivity control vs running 12-02-14 @ 700.28)
    add_case(
        "【假设】夜间臂3 纯保精度对照 DSEF=0(ACC=4.20)+KVEV_COMPACT(+0.85%P) 名额26+6",
        0,
        4.20,
        26,
        pt_kv085,
        0.85,
        [1920, 1936, 1952, 1968],
    )
    return cases


def main() -> int:
    prepare_single_stress_inputs()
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
        f"[night_acc416] Running {len(cases)} cases / {len(tasks)} points across 4 workers...",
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
    summary_picks = {}

    for idx, c in enumerate(cases):
        rows = sorted(by_case[idx], key=lambda z: z["lanes"])
        good_90 = [x for x in rows if x["ok"]]
        good_zf = [x for x in rows if x["ok_zerofit_anchor"]]
        pick_90 = max(good_90, key=lambda z: z["per_gpu"]) if good_90 else None
        pick_zf = max(good_zf, key=lambda z: z["per_gpu"]) if good_zf else pick_90
        lv = c["levers"]
        results.append(
            dict(
                name=c["name"],
                levers=lv,
                gpus=40,
                pick=pick_90,
                pick_zerofit_anchor=pick_zf,
                scan=rows,
            )
        )
        if pick_zf is not None:
            summary_picks[c["name"]] = dict(
                dsef=lv["dsef"],
                acc=f"{lv['acc']:.2f}",
                accsef=f"{lv['acc']:.2f}" if lv["dsef"] == 1 else "",
                lanes=int(pick_zf["lanes"]),
                cap=int(lv["cap"]),
                xs=int(lv["extra"]),
                res=int(lv["reserve"]),
                pck=1,
                chunk=8192,
                store_nodes=5,
                mcn="80 86 84 83 82",
                dpkv_step_ms=0.0,
                kvev_compact_gain_pct=lv["kvev_compact_gain_pct"],
                pred_per_gpu=round(float(pick_zf["per_gpu"]), 2),
                gain_vs_12_02_05_pct=round(
                    (float(pick_zf["per_gpu"]) - 669.09) / 669.09 * 100.0, 2
                ),
                pred_tpot_p50=round(float(pick_zf["tpot_p50"]), 2),
                pred_ttft_p90=round(float(pick_zf["ttft_p90"]), 2),
                pred_p_util=round(float(pick_zf["p_util"]), 3),
                pred_pool_p90=round(float(pick_zf.get("pool_use_p90", 0.0)), 3),
                pred_uncached=round(float(pick_zf["uncached"]), 1),
                pred_l3_end_pct=round(float(pick_zf["l3_end_vs_line"]) * 100.0, 1),
            )
        for x in rows:
            fe = x["l3_first_eviction"][0] if x.get("l3_first_eviction") else None
            tag = (
                "过(P<=0.90)"
                if x["ok"]
                else ("过(同12-02-05水位)" if x["ok_zerofit_anchor"] else "不过")
            )
            txt_lines.append(
                "  %-58s %4d路：%6.2f /GPU  TPOT %5.2f(p90 %5.2f)  首p50 %4.2f p90 %5.2f  P %.3f  每卡 %5.2f/%2d  现算 %5.0f  池p90 %.3f  存储末 %4.1f%%  淘汰 %s  %s"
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
                    tag,
                )
            )

    elapsed = round(time.time() - t0, 1)
    replay_doc = dict(
        at=time.strftime("%Y-%m-%d %H:%M"),
        出处="夜间 19:25+ 15ms 档零经验缩放 vNext 候选选点（锁定 ACCSEF=4.16 直测值，n2_dpkv 步长记 0.00ms，100% 独立前置单压表 + kvcache R1-R5 确定性物理规则）",
        elapsed_s=elapsed,
        rule="CAP + XS == 32, early_slot == 1, 0 Evict, TPOT p50 <= 15.40 ms, TTFT p90 <= 13.0 s, P_util <= 0.958 (aligned with 12-02-05 zero-fit anchor P_util=0.955)",
        results=results,
    )
    (HERE / "r12_night_acc416.json").write_text(
        json.dumps(replay_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (HERE / "r12_night_acc416.txt").write_text(
        "\n".join(txt_lines) + "\n", encoding="utf-8"
    )
    (HERE / "night_1925_picks.json").write_text(
        json.dumps(
            dict(
                schema_version="1.0",
                generated_at=replay_doc["at"],
                locked_accsef="4.16",
                dpkv_step_credit_ms=0.0,
                baseline_12_02_05_tok_s_per_gpu=669.09,
                plus_5pct_gate_tok_s_per_gpu=702.54,
                running_12_02_14_pred_tok_s_per_gpu=700.28,
                candidates=summary_picks,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[night_acc416] Done in {elapsed}s -> night_1925_picks.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
