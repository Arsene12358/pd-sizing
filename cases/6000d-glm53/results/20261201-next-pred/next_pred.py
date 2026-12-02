#!/usr/bin/env python3
"""12-01 中午总控要的三件回放（抄送 kvcache）。和 fx2_pred.py 同一套输入和校准（P 表 x0.947，D 每步 x1.073），多四个开关、多几项存储输出。
回放用 p15d1 复盘目录 lag2/ 里的副本（= lag/ 加两处：L3_STATE_SCALE 开关、返回每次写后的存储字节 l3log；开关取 1.0 时和原样一样）。
每份 case 的开关（IN.json 给值）：
  kp、route、p_gain、d_step_rel、cap、l3_scale、grid   同 fx2_pred.py
  ca_th        缓存感知门槛（route=1 时；默认 8192）
  wof          1 = WRITE_ON_FREE：状态被每路上限释放前，若还没写进存储，先补写
  l3_low       淘汰后腾到的比例（默认 0.70 = 实际日志的 required 0.20 x 上限；fx2 登记时用的是 0.856，一遍只删 4.4 %）
  state_scale  状态写进存储时按这个倍数记字节（只改容量账），用来把状态写入比例换成 38 % / 50 %
  nobreak      1 = 网格上每一档都算，不在第一档不过时停
  delay        延迟写状态的 N（SGLANG_X_MAMBA_STORAGE_DELAY_TOKENS，默认 2,000,000）
  early_slot   1 = D 的位置在 KV 留位那一刻就占（现在引擎的做法），一张卡最多 名额 + extra（默认 8）个，在解的不超过名额；0 = 原样，开始解时才占（= 晚分配）
  free_drop    1 = 被每路上限释放的那一轮状态不再算在主机层里（lag2 的 FREE_DROPS_HOST；原样的回放只看流在不在主机 LRU）
  hold         1 = overlap 下结束的请求在 D 上多占一步名额（lag2 的 OVL_HOLD_STEP），TPOT 不动；这时 d_step_rel 用不扣“多跑一步”的每步省时
  acc          固定接受长度换成这个值（默认 4.2）
  p_extra      每条请求算完后在 P 里多待的秒数（lag2 的 P_EXTRA_LAT；分块 8,192 用 0.7），这段时间照旧占着 D 上预留的位置
多出的输出：状态写入比例（窗口里算完的请求中，状态最后写进存储的比例）、窗口起点和终点的存储字节、窗口末占淘汰线（0.90 x 容量）的比例、窗口内最高、首次淘汰时刻（从窗口起点算，秒）。
用法（在新栈 case 目录）：python3 next_pred.py IN.json OUT.json"""

import json, os, sys, time, bisect

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "../20261130-p15d1-review")
P4 = os.path.expanduser("~/toklin-work/pdsize_pin4")
os.environ["PIN4_RA_DIR"] = os.path.join(R, "lag2")
sys.path.insert(0, P4)
sys.path.insert(0, os.path.abspath("code/pdsize"))
import pin4, sizing

RA = pin4.RA
assert RA.__file__.startswith(os.path.join(R, "lag2")), RA.__file__
IN0 = json.load(open(os.path.join(P4, "r10_p15s_on_1712.json")))
D = IN0["decode"]
args = sys.argv[1:]
C = json.load(open(args[0]))
OUT = args[1]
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
LAST = {}
_run = sizing.run


def run(job, keep=False):
    RA.CACHE_AWARE_TH = SW["ca_th"] if SW.get("route") else None
    RA.STORE_LATEST_ONLY = False
    RA.CLIENT_LAG = 0.0
    RA.WRITE_ON_FREE = bool(SW.get("wof"))
    RA.L3_STATE_SCALE = SW.get("state_scale", 1.0)
    RA.FREE_DROPS_HOST = bool(SW.get("free_drop"))
    RA.EARLY_SLOT = bool(SW.get("early_slot"))
    RA.EARLY_SLOT_EXTRA = SW.get("extra", 8)
    RA.OVL_HOLD_STEP = bool(SW.get("hold"))
    RA.P_EXTRA_LAT = SW.get("p_extra", 0.0)
    out = _run(job, keep=keep)
    if keep:
        LAST["res"] = out[1]
    return out


sizing.run = run


def lever(
    d_step_rel=0.0,
    cap=24,
    p_gain=0.0,
    route=0,
    kp=6,
    grid=None,
    l3_scale=1.0,
    ca_th=8192,
    wof=0,
    l3_low=0.70,
    state_scale=1.0,
    nobreak=0,
    free_drop=0,
    early_slot=0,
    extra=8,
    delay=None,
    hold=0,
    acc=None,
    p_extra=0.0,
):
    o = dict(
        BASE,
        curve_scale=1.073 * (1 - d_step_rel),
        max_running_per_card=cap,
        p_scale=0.947 * (1 + p_gain),
        l3=dict(BASE["l3"], cap_bytes=BASE["l3"]["cap_bytes"] * l3_scale, low=l3_low),
    )
    if acc is not None:
        o["acc"] = (
            acc  # 12-01 晚加（总控要）：固定接受长度换成别的值（SPEED-Bench 重测后按比例改时的后果）
        )
    if delay is not None:
        o["l3_delay_tokens"] = (
            delay  # 12-01 18:0x 加（kvcache 要扫）：延迟写状态的 N（引擎算过的 token），默认照登记时的 2,000,000
        )
    return dict(
        over=o,
        sw=dict(
            route=route,
            ca_th=ca_th,
            wof=wof,
            state_scale=state_scale,
            free_drop=free_drop,
            early_slot=early_slot,
            extra=extra,
            hold=hold,
            p_extra=p_extra,
        ),
        kp=kp,
        grid=grid,
        nobreak=nobreak,
    )


def store(res, cap, high):
    t0 = res["T_p"]
    t1 = t0 + res["wall"]
    lg = res.get("l3log") or []
    ts = [x[0] for x in lg]
    at = lambda t: (
        sum({e: b for (tt, e, b) in lg[: bisect.bisect_right(ts, t)]}.values())
        if lg
        else 0.0
    )  # 各存储到 t 为止最后一次的字节，加起来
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
    prof = [x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1]
    lt = {}
    lc = {}
    for x in prof:  # 窗口里每请求离路径上最深的检查点差多少 token，按原因分（和 summarize 的 lost_tokens_by 同一算法）
        if x.get("ck") and x.get("K"):
            lt[x["ck"]] = lt.get(x["ck"], 0) + x["K"] - (x["isl"] - x["miss"])
            lc[x["ck"]] = lc.get(x["ck"], 0) + 1
    return dict(
        lost_tokens_by={k: round(v / max(1, len(prof)), 1) for k, v in lt.items()},
        lost_by=lc,
        state_write_share=round(
            sum(1 for x in win if x.get("t_ck") is not None) / max(1, len(win)), 4
        ),
        l3_bytes_start=at(t0),
        l3_bytes_end=end,
        l3_end_vs_line=round(end / (high * cap), 4),
        l3_peak_vs_line=round(peak / (high * cap), 4),
    )


ok = lambda x: x["p_util"] <= 0.90 and x["ttft_p90"] <= 15.0 and x["tpot_p50"] <= 15.4
res = []
for name, kw in C["cases"]:
    L = lever(**kw)
    SW.clear()
    SW.update(L["sw"])
    rows = []
    t = time.time()
    l3 = L["over"]["l3"]
    for lanes in L["grid"]:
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
        x["l3_first_eviction"] = r.get("l3_first_eviction")
        x.update(store(LAST["res"], l3["cap_bytes"], l3["high"]))
        x["ok"] = ok(x)
        rows.append(x)
        R_ = LAST["res"]
        t0_ = R_["T_p"]
        t1_ = t0_ + R_["wall"]
        nr = R_["ranks"] * (
            R_["engines"] if isinstance(R_.get("engines"), int) else 1
        )  # 占着名额却没在解的时间占比（留位到开始解），早分配时就是空等 P 的名额
        kl = {}
        pool = BASE[
            "pool"
        ]  # 12-01 19:0x 加（总控要核名额 25 / 26 放不放得进 D 的 KV 池）：窗口里每 rank 每秒的 KV 池占用，均值 / p90 / 最高，和等过 KV 的请求占比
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
        lr = [
            q
            for q in R_["records"]
            if not q["primer"]
            and t0_ <= q["t_start"] < t1_
            and (q.get("l3_tokens") or q.get("l3_ckpt"))
        ]  # kvcache 18:5x 要的：窗口里靠存储读回的请求数，和读回的 token 摊到每请求（全部请求平均，同 pin4 的 l3_tokens）
        x["l3_read_reqs"] = len(lr)
        x["l3_tokens_per_req"] = round(r.get("l3_tokens") or 0, 1)
        x["l3_tokens_per_read"] = round(
            sum(q.get("l3_tokens") or 0 for q in lr) / max(1, len(lr))
        )
        x["slot_idle_share"] = round(
            sum(
                max(0.0, min(q["t_first"], t1_) - max(q["t_admit"], t0_))
                for q in R_["records"]
                if q.get("t_admit") is not None
                and q.get("t_first") is not None
                and q["osl"] > 1
            )
            / (R_["wall"] * nr * kw.get("cap", 24)),
            4,
        )
        fe = x["l3_first_eviction"][0] if x["l3_first_eviction"] else None
        print(
            "  %-44s %5d 路：%6.1f /GPU  TPOT %5.2f  首p90 %5.2f  P %.3f  每卡 %5.2f / %d  现算 %6.0f  状态写入 %4.1f %%  存储 窗口末 %.3e B = 线的 %5.1f %%（峰 %5.1f %%）首次淘汰 %s  %s"
            % (
                name,
                lanes,
                x["per_gpu"],
                x["tpot_p50"],
                x["ttft_p90"],
                x["p_util"],
                x["per_card"],
                kw.get("cap", 24),
                x["uncached"],
                100 * x["state_write_share"],
                x["l3_bytes_end"],
                100 * x["l3_end_vs_line"],
                100 * x["l3_peak_vs_line"],
                "无" if fe is None else "%.0f s" % fe,
                "过" if x["ok"] else "不过",
            ),
            flush=True,
        )
        if not x["ok"] and not L["nobreak"]:
            break
    good = [x for x in rows if x["ok"]]
    res.append(
        dict(
            name=name,
            levers=kw,
            gpus=16 + 4 * L["kp"],
            pick=good[-1] if good else None,
            scan=rows,
            seconds=round(time.time() - t),
        )
    )
    json.dump(
        dict(
            at=time.strftime("%Y-%m-%d %H:%M"),
            inputs=C,
            rule="P <= 0.90, 首 token p90 <= 15 s, TPOT p50 <= 15.4 ms",
            results=res,
        ),
        open(OUT, "w"),
        indent=1,
        ensure_ascii=False,
    )
