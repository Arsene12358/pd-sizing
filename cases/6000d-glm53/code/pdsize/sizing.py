#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: entry point of the sizing: stage-1 replay with an ideal prefill, the rate-matching formula (simple mode), the per-lane replay (complex mode), predictions at given lane counts.
# Replace for your environment: the config keys (they name SGLang PP / DEP launch settings); the decode model (TPOT by requests per card of ONE lock-step DEP engine); the SLA statistics (TPOT p50, first-token p90).
"""P:D sizing from a dataset, the two single stresses and an SLA, in two modes on the same inputs.

  simple   the reference rate matching (the deck this method started from): decode batch at the TPOT target from the
           even curve, decode request rate = batch / (output length x TPOT), matched with the rate the prefill engines carry,
           lanes = rate x (first-token time + decode time + time between requests). No replay in this stage.
  complex  replay of the client per lane count: requests are bound to decode cards by the router's rule, TPOT follows the state
           (curve at the mean per card + imbalance coefficient x excess of the busiest card), the prefill engines work in
           rounds inside the replay at the token throughput the prefill single stress measured, KV space and running slots
           are queues. Lane count = the last one before the SLA fails for the first time, going up from below.

Every number used comes from the config: the SLA (targets, the statistic each applies to, tolerance), the budget, the client
block (the test definition), the router rule, the launch line / boot log values of both engines (cards, KV pool, reserve,
running caps, forward size, state checkpoints), the single-stress results (decode curve + imbalance coefficient, prefill
table). The speculative acceptance length is the one declared convention: the decode single stress pins it, the config and
the curve file carry it. Nothing has a default in this file. "settings" holds what is not a model parameter: eps = numerical precision of the bisections,
repeats = batches per level of the single stress (stage 1 prepares that many).

usage: sizing.py CONFIG.json stage1 | solve | at KD,KP,LANES [...]      (results in the directory "out" of the config)
"""

import argparse, fcntl, hashlib, json, multiprocessing as mp, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import replay_agentx as RA

DATA = None
CFG = None
TABLE = None
STAT = {
    "p50": 500,
    "p90": 900,
    "p99": 990,
}  # permille index of the statistics an SLA may name
MAX_JOBS = 4  # protects the machine, not a model parameter: worker processes of one run
LOCK = os.path.join(tempfile.gettempdir(), "pdsize.sizing.lock")


# ---------- single-stress results ----------
def curve_ms(pts, b):
    """even curve: (TPOT ms at b requests per card, beyond): linear between measured levels, the first level's value below it,
    the last slope beyond the last level (beyond = True: not measured there)"""
    if b <= pts[0][0]:
        return pts[0][1], False
    if b > pts[-1][0]:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        return y1 + (y1 - y0) * (b - x1) / (x1 - x0), True
    (x0, y0), (x1, y1) = next((p, q) for p, q in zip(pts, pts[1:]) if p[0] <= b <= q[0])
    return y0 + (y1 - y0) * (b - x0) / (x1 - x0), False


def curve_inv(pts, target):
    """requests per card at which the even curve reaches the target; (last level, True) when the curve ends below the target"""
    if pts[0][1] > target:
        return None, False
    if pts[-1][1] <= target:
        return pts[-1][0], True
    (x0, y0), (x1, y1) = next(
        (p, q) for p, q in zip(pts, pts[1:]) if p[1] <= target <= q[1]
    )
    return x0 + (x1 - x0) * (target - y0) / (y1 - y0), False


class PTable:
    """prefill single stress: the token throughput of ONE engine at saturation (tps_sat, uncached tokens per second) and, per
    stressed point, the utilisation (its uncached tokens per second per engine / tps_sat) with the first-token times the client
    saw (mean and the permille quantiles q[0..1000], seconds). Between two points every quantile is interpolated linearly in
    the utilisation; below the lowest point the lowest point is used; above the highest: not measured (None).
    Requests per second of one engine for a lane count = utilisation x tps_sat / uncached tokens per request at that lane count."""

    def __init__(self, j):
        self.sat = j["tps_sat"]
        self.confirmed = j["saturation_confirmed"]
        self.pts = sorted(j["points"], key=lambda p: p["util"])
        self.lo = self.pts[0]["util"]
        self.hi = self.pts[-1]["util"]
        if "levels" not in j:
            raise SystemExit(
                "the prefill table %r has no 'levels' (requests inside the engine -> uncached tokens per second): build it again with code/pdsize/ptable_psb.py"
                % j.get("name")
            )
        self.handover = j.get(
            "handover_levels"
        )  # full-stack stress only: (requests inside, seconds from the last forward to the first token)
        self.levels = sorted(
            (c, v) for c, v in j["levels"]
        )  # (requests inside the engine, uncached tokens per second): what the replay's prefill engine runs at

    def at(self, u):
        if u > self.hi:
            return None
        if u <= self.lo:
            p = self.pts[0]
            return dict(mean=p["ttft_mean"], q=p["q"])
        a, b = next(
            (p, q)
            for p, q in zip(self.pts, self.pts[1:])
            if p["util"] <= u <= q["util"]
        )
        w = (u - a["util"]) / (b["util"] - a["util"])
        return dict(
            mean=a["ttft_mean"] + w * (b["ttft_mean"] - a["ttft_mean"]),
            q=[x + w * (y - x) for x, y in zip(a["q"], b["q"])],
        )

    def max_util_within(self, limit, permille):
        """(highest utilisation at which the first-token statistic stays within the limit, what ends it)"""
        v = [(p["util"], p["q"][permille]) for p in self.pts]
        if v[0][1] > limit:
            return None, "first-token limit"
        for (u0, y0), (u1, y1) in zip(v, v[1:]):
            if y1 > limit:
                return u0 + (u1 - u0) * (limit - y0) / (y1 - y0), "first-token limit"
        return v[-1][0], (
            "saturation"
            if self.confirmed
            else "end of the measured table (saturation not confirmed)"
        )


def draw(q, u):
    x = u * 1000.0
    i = min(999, int(x))
    return q[i] + (q[i + 1] - q[i]) * (x - i)


def bisect(f, lo, hi, eps):
    """root of a decreasing f between lo (f > 0) and hi (f <= 0), to the relative precision eps"""
    while hi - lo > eps * hi:
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


# ---------- config ----------
def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10]


KEYS = {
    "": (
        "dataset",
        "out",
        "client",
        "router",
        "decode",
        "prefill",
        "sla",
        "budget",
        "settings",
    ),
    "client": RA.CLIENT_KEYS,
    "router": ("decode_rank_policy",),
    "decode": (
        "ranks",
        "gpus",
        "pool",
        "reserve",
        "max_running_per_card",
        "acceptance_length",
        "curve",
    ),
    "prefill": (
        "name",
        "gpus",
        "max_running",
        "chunk",
        "state_slots",
        "schedule_policy",
        "aging_factor",
        "requests_per_forward",
        "cache_hit_rate",
        "table",
    ),
    "sla": ("tpot_ms", "tpot_stat", "ttft_s", "ttft_stat", "tolerance"),
    "budget": ("gpus", "decode_engines"),
    "settings": ("repeats", "eps"),
}


def load(path):
    """the config: every key of KEYS has to be there and no other key may be. decode.ranks / pool / reserve / max_running_per_card /
    acceptance_length are the decode engine's launch-line and boot-log values (so stage 1 runs before any decode curve exists);
    the curve file (points + imbalance coefficient) is needed for solve / at and has to carry the same engine values."""
    c = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    rd = lambda p: p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
    for blk, keys in KEYS.items():
        if blk and blk not in c:
            continue
        have = c if blk == "" else c[blk]
        miss = [k for k in keys if k not in have]
        extra = [k for k in have if k not in keys]
        if miss or extra:
            raise SystemExit(
                "config %s%s: missing %s, unknown %s"
                % (path, " block " + blk if blk else "", miss, extra)
            )
    if c["router"]["decode_rank_policy"] != "least_in_flight":
        raise SystemExit(
            "router rule %r is not implemented in the replay (implemented: least_in_flight)"
            % c["router"]["decode_rank_policy"]
        )
    h = c["prefill"]["cache_hit_rate"]
    if h is not None and not (isinstance(h, (int, float)) and 0 < h < 1):
        raise SystemExit(
            "config %s: prefill.cache_hit_rate has to be null or a share between 0 and 1 (e.g. 0.9454), got %r"
            % (path, h)
        )
    if c["prefill"]["schedule_policy"] not in ("fcfs", "shortest-prefill-first"):
        raise SystemExit(
            "prefill.schedule_policy %r is not implemented in the replay (implemented: fcfs, shortest-prefill-first)"
            % c["prefill"]["schedule_policy"]
        )
    if c["prefill"]["schedule_policy"] == "shortest-prefill-first" and (
        c["prefill"]["aging_factor"] is None or not c["prefill"]["requests_per_forward"]
    ):
        raise SystemExit(
            "config %s: shortest-prefill-first needs prefill.aging_factor (launch line) and prefill.requests_per_forward"
            % path
        )
    if c["sla"]["tpot_stat"] not in STAT or c["sla"]["ttft_stat"] not in STAT:
        raise SystemExit("SLA statistics have to be one of %s" % sorted(STAT))
    if not os.path.exists(rd(c["dataset"])):
        raise SystemExit(
            "config %s: dataset file %s not found" % (path, rd(c["dataset"]))
        )
    c["dataset"] = rd(c["dataset"])
    c["out"] = rd(c["out"])
    d = c["decode"]
    cf = rd(d["curve"])
    d["curve_file"] = cf
    if not d["pool"] > 0:
        raise SystemExit(
            "config %s: decode.pool has to be the KV pool of one card in tokens (boot log)"
            % path
        )
    if c["budget"]["decode_engines"] != 1:
        raise SystemExit(
            "config %s: budget.decode_engines has to be 1 (the complex mode replays one decode engine with a whole number of prefill engines)"
            % path
        )
    if os.path.exists(cf):
        j = json.load(open(cf))
        for k in (
            "ranks",
            "pool",
            "reserve",
            "max_running_per_card",
            "acceptance_length",
        ):  # the curve was measured on the engine the config describes
            if k in j and j[k] != d[k]:
                raise SystemExit(
                    "config %s: decode.%s = %s, but the curve file %s was measured with %s"
                    % (path, k, d[k], cf, j[k])
                )
        d.update(
            name=j["name"],
            alpha=j["imb_alpha_ms"],
            curve=sorted(tuple(x) for x in j["points"]),
        )
    else:
        d.update(name=None, alpha=None, curve=None)
    p = c["prefill"]
    tf = rd(p["table"])
    p["table_file"] = tf
    p["table"] = json.load(open(tf)) if os.path.exists(tf) else None
    c["ident"] = dict(
        config=os.path.abspath(path),
        dataset_md5=md5(c["dataset"]),
        curve_md5=md5(cf) if d["curve"] else None,
        table_md5=md5(tf) if p["table"] else None,
        code_md5={
            f: md5(os.path.join(HERE, f)) for f in ("sizing.py", "replay_agentx.py")
        },
        client=c["client"],
        sla=c["sla"],
        budget=c["budget"],
        settings=c["settings"],
        router=c["router"],
        decode=dict(
            name=d["name"],
            ranks=d["ranks"],
            gpus=d["gpus"],
            pool=d["pool"],
            reserve=d["reserve"],
            alpha=d["alpha"],
            max_running_per_card=d["max_running_per_card"],
            acceptance_length=d["acceptance_length"],
            curve=d["curve"],
        ),
        prefill=dict(
            name=p["name"],
            gpus=p["gpus"],
            cache_hit_rate=p["cache_hit_rate"],
            table=os.path.basename(tf),
            table_name=(p["table"] or {}).get("name"),
            max_running=p["max_running"],
            chunk=p["chunk"],
            state_slots=p["state_slots"],
            schedule_policy=p["schedule_policy"],
            aging_factor=p["aging_factor"],
            requests_per_forward=p["requests_per_forward"],
        ),
    )
    c["ident"]["rules"] = rules(c)
    return c


def rules(c):
    """the scheduling rules the complex mode replays (what the engines and the router do), in words, with the configuration
    values they are read from. Stored in every result (inputs.rules) and printed with it."""
    p = c["prefill"]
    d = c["decode"]
    ho = (p["table"] or {}).get("handover_levels")
    return dict(
        prefill_engine="a conversation stays on one prefill engine; conversations are given to the engines in turn (session-aware router)",
        prefill_schedule=(
            "shortest-prefill-first: of the waiting requests the one with the least prefill work goes first, aging factor %g, at most %d requests per forward (prefill.schedule_policy)"
            % (p["aging_factor"], p["requests_per_forward"])
        )
        if p["schedule_policy"] == "shortest-prefill-first"
        else "first come first served (prefill.schedule_policy)",
        prefill_forward="one forward takes at most %d uncached tokens, at most %d requests run at once (prefill.chunk, prefill.max_running)"
        % (p["chunk"], p["max_running"]),
        prefill_checkpoints="an engine keeps the checkpoints of the %d conversations it served last; any other conversation's next prompt is computed whole (prefill.state_slots)"
        % (p["state_slots"] // 2),
        handover=(
            "%.2f-%.2f s from the last forward to the first token, by requests inside the prefill engine (prefill table, handover_levels)"
            % (min(h for _, h in ho), max(h for _, h in ho))
        )
        if ho
        else "none: the prefill table has no hand-over times",
        decode_card="the card with the fewest requests in flight, among equals the first from a random card (router.decode_rank_policy = %s)"
        % c["router"]["decode_rank_policy"],
        decode_admission="a request holds prompt + %d tokens of its card's KV pool and one of %d running slots; without either it waits, first come first served (decode.reserve, decode.max_running_per_card)"
        % (d["reserve"], d["max_running_per_card"]),
        decode_speed="TPOT = decode curve at the mean requests per card + %s ms x the requests the busiest card has above the mean (decode curve file)"
        % d["alpha"],
    )


def _init(cfg_path):
    global DATA, CFG, TABLE
    CFG = load(cfg_path)
    DATA = json.load(open(CFG["dataset"]))
    TABLE = PTable(CFG["prefill"]["table"]) if CFG["prefill"]["table"] else None


def kd_max(cfg):
    return min(
        cfg["budget"]["gpus"] // cfg["decode"]["gpus"], cfg["budget"]["decode_engines"]
    )


# ---------- one replay (worker) ----------
def run(job, keep=False):
    """job = (lanes, mode, x): 'ideal' -> ideal prefill (first token at once), TPOT fixed at x ms; 'real' -> the full serving model with x prefill engines working in rounds"""
    lanes, mode, x = job
    d = CFG["decode"]
    p = CFG["prefill"]
    cl = CFG["client"]
    if mode == "ideal":
        sv = dict(ranks=d["ranks"], tpot_ms=x)
    else:
        sv = dict(
            ranks=d["ranks"],
            pool=d["pool"],
            reserve=d["reserve"],
            max_per_card=d["max_running_per_card"],
            curve=d["curve"],
            alpha=d["alpha"],
            p_engine=dict(
                kp=x,
                handover=TABLE.handover,
                levels=TABLE.levels,
                max_running=p["max_running"],
                chunk=p["chunk"],
                state_slots=p["state_slots"],
                rule={"fcfs": "fcfs", "shortest-prefill-first": "spf"}[
                    p["schedule_policy"]
                ],
                aging=p["aging_factor"],
                batch=p["requests_per_forward"],
            ),
        )
    res = RA.replay(DATA, lanes, sv, cl)
    s = RA.summarize(res)
    return (s, res) if keep else s


# ---------- stage 1: what the decode single stress has to be fed ----------
def stage1_level(b):
    """ideal prefill, TPOT = target. For the level b requests per card: a lane count whose time-average per card is next to b
    (bisection over whole lane counts; the count is not strictly monotone in the lanes, so this is the crossing the bisection
    brackets), the mean context of what is in decode there and contexts drawn for the decode single stress."""
    cfg = CFG
    target = cfg["sla"]["tpot_ms"]
    ranks = cfg["decode"]["ranks"]
    seen = {}

    def f(L):
        if L not in seen:
            seen[L] = run((L, "ideal", target), keep=True)
        return seen[L][0]["per_card"]

    lo = hi = (
        ranks * b
    )  # start: one lane per request in decode; widened until it brackets the level
    while f(lo) > b and lo > 1:
        lo = max(1, lo // 2)
    while f(hi) < b:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) < b:
            lo = mid
        else:
            hi = mid
    L = lo if abs(f(lo) - b) <= abs(f(hi) - b) else hi
    s, res = seen[L]
    s = dict(s)
    s["level"] = b
    s["contexts"] = RA.contexts(
        res, b * ranks * cfg["settings"]["repeats"], cfg["client"]["seed"]
    )
    return b, s


def stage1_key(cfg):
    return dict(
        dataset_md5=cfg["ident"]["dataset_md5"],
        client=cfg["client"],
        tpot_ms=cfg["sla"]["tpot_ms"],
        ranks=cfg["decode"]["ranks"],
        max_running_per_card=cfg["decode"]["max_running_per_card"],
        repeats=cfg["settings"]["repeats"],
        code_md5=cfg["ident"]["code_md5"],
    )


def stage1(cfg, pool):
    return dict(
        key=stage1_key(cfg),
        levels={
            str(b): s
            for b, s in pool.map(
                stage1_level, range(1, cfg["decode"]["max_running_per_card"] + 1)
            )
        },
    )


def level_facts(cfg, st1, b):
    """output length, time between requests and uncached tokens per request at b per card (simple mode): client + dataset facts
    read from stage 1, linear between levels. Uncached tokens per request = the level's mean input length x (1 - hit rate) when
    the configuration gives the prefix-cache hit rate (prefill.cache_hit_rate); else the replay's own value (a cache that loses nothing)."""
    lv = st1["levels"]
    n = max(int(k) for k in lv)
    b = min(max(1.0, b), float(n))
    i = min(n - 1, int(b))
    w = b - i
    a, c = lv[str(i)], lv[str(i + 1)]
    osl, off, unc, isl = (
        a[k] + w * (c[k] - a[k])
        for k in ("osl_mean", "off_time", "uncached_mean", "isl_mean")
    )
    hit = cfg["prefill"]["cache_hit_rate"]
    return osl, off, (isl * (1.0 - hit) if hit is not None else unc)


# ---------- simple mode ----------
def simple_row(cfg, st1, kd, kp, b, extra):
    d = cfg["decode"]
    p = cfg["prefill"]
    tp, beyond = curve_ms(d["curve"], b)
    osl, off, unc = level_facts(cfg, st1, b)
    rate = kd * b * d["ranks"] / (osl * tp / 1000.0)
    g = kd * d["gpus"] + kp * p["gpus"]
    u = (
        rate * unc / kp / TABLE.sat
    )  # utilisation of one prefill engine: uncached tokens per second it gets / what it computes at saturation
    if u > TABLE.hi * (1 + cfg["settings"]["eps"]):
        return dict(
            mode="simple",
            kd=kd,
            kp=kp,
            gpus=g,
            fail="prefill load beyond the measured table (utilisation %.2f)" % u,
        )
    tt = TABLE.at(
        min(u, TABLE.hi)
    )  # b comes from a bisection: a load within the numerical precision above the top point is the top point
    return dict(
        mode="simple",
        kd=kd,
        kp=kp,
        gpus=g,
        per_card=b,
        beyond_curve=beyond,
        lanes=rate * (tt["mean"] + osl * tp / 1000.0 + off),
        tpot_p50=tp,
        tpot_p90=None,
        ttft_mean=tt["mean"],
        ttft_p50=tt["q"][500],
        ttft_p90=tt["q"][900],
        rate=rate,
        rate_per_p_engine=rate / kp,
        p_util=u,
        uncached=unc,
        cache_hit_rate=p["cache_hit_rate"],
        out_tok_s=rate * osl,
        per_gpu=rate * osl / g,
        osl=osl,
        off_time=off,
        **extra,
    )


def simple(cfg, st1):
    """the deck's rate matching: decode batch at the TPOT target, prefill rate within the first-token limit, the smaller side sets the rate"""
    d = cfg["decode"]
    p = cfg["prefill"]
    sla = cfg["sla"]
    eps = cfg["settings"]["eps"]
    if sla["tpot_stat"] != "p50":
        return dict(
            mode="simple",
            fail="the simple mode has one TPOT value (every card equally full), reported as p50; the SLA names "
            + sla["tpot_stat"],
        )
    b, curve_end = curve_inv(d["curve"], sla["tpot_ms"])
    if b is None:
        return dict(
            mode="simple",
            fail="the even curve is above the TPOT target at its first level",
        )
    um, ended = TABLE.max_util_within(sla["ttft_s"], STAT[sla["ttft_stat"]])
    if um is None:
        return dict(
            mode="simple",
            fail="the prefill table is above the first-token limit at its lowest load",
        )
    cap = (
        lambda x: um * TABLE.sat / level_facts(cfg, st1, x)[2]
    )  # requests per second one prefill engine carries with the request mix of the level x
    osl = level_facts(cfg, st1, b)[0]
    rd = b * d["ranks"] / (osl * curve_ms(d["curve"], b)[0] / 1000.0)
    rows = []
    for kd in range(1, kd_max(cfg) + 1):
        for kp in range(1, (cfg["budget"]["gpus"] - kd * d["gpus"]) // p["gpus"] + 1):
            bb = b
            lim = "decode"
            if (
                kp * cap(b) < kd * rd
            ):  # prefill carries less than decode could take at the target: the batch settles lower (the same relation read from the prefill side)
                lim = "prefill"
                h = lambda x: (
                    kp
                    * cap(x)
                    * level_facts(cfg, st1, x)[0]
                    * curve_ms(d["curve"], x)[0]
                    / 1000.0
                    / (kd * d["ranks"])
                    - x
                )
                bb = bisect(h, 0.0, b, eps)
            rows.append(
                simple_row(
                    cfg,
                    st1,
                    kd,
                    kp,
                    bb,
                    dict(
                        limited_by=lim,
                        curve_end=curve_end and lim == "decode",
                        p_util_limit=um,
                        p_util_limit_from=ended,
                        p_rate_limit=cap(bb),
                    ),
                )
            )
    good = [r for r in rows if not r.get("fail")]
    if not good:
        return dict(
            mode="simple", fail="no whole number of engines fits the budget", rows=rows
        )
    return dict(mode="simple", pick=max(good, key=lambda r: r["per_gpu"]), rows=rows)


def simple_at(cfg, st1, kd, kp, lanes):
    """the same relation read at a given configuration and lane count: the batch b per card at which the row's lanes are the
    given ones (a row's lanes grow with b). The batch goes up to the cards' limit or to the batch at which the prefill engines
    reach the top of their table, whichever comes first; a lane count above that batch's lanes is not an operating point."""
    d = cfg["decode"]
    p = cfg["prefill"]
    eps = cfg["settings"]["eps"]
    g = kd * d["gpus"] + kp * p["gpus"]
    top = float(d["max_running_per_card"])

    def util(b):  # load of one prefill engine when every card decodes b requests
        osl, _, unc = level_facts(cfg, st1, b)
        return (
            kd
            * b
            * d["ranks"]
            / (osl * curve_ms(d["curve"], b)[0] / 1000.0)
            * unc
            / kp
            / TABLE.sat
        )

    plim = util(top) > TABLE.hi
    bmax = (
        bisect(lambda b: TABLE.hi - util(b), 0.0, top, eps) * (1 - eps) if plim else top
    )
    most = simple_row(cfg, st1, kd, kp, bmax, {})
    if lanes > most["lanes"] * (1 + eps):
        return dict(
            mode="simple",
            kd=kd,
            kp=kp,
            gpus=g,
            lanes=lanes,
            lanes_most=most["lanes"],
            fail=(
                "the prefill engines carry at most %.0f lanes here (%.0f per GPU): %.0f %% fewer than asked"
                if plim
                else "the decode cards carry at most %.0f lanes here (%.0f per GPU): %.0f %% fewer than asked"
            )
            % (most["lanes"], most["per_gpu"], 100 * (1 - most["lanes"] / lanes)),
        )
    b = bisect(
        lambda x: lanes - simple_row(cfg, st1, kd, kp, x, {})["lanes"], 0.0, bmax, eps
    )
    r = simple_row(cfg, st1, kd, kp, b, {})
    r["lanes_given"] = lanes
    return r


# ---------- complex mode ----------
def complex_at(cfg, lanes, kp):
    """one decode engine with `lanes` lanes and kp prefill engines: one replay; the prefill engines work in rounds inside it, so
    the first-token times, the request rate and the load of the prefill engines come out together (no matching step)."""
    s = dict(run((lanes, "real", kp)))
    s["rate_per_p_engine"] = s["rate"] / kp
    s["p_util"] = s["uncached_tok_s"] / kp / TABLE.sat
    s["replays"] = 1
    return s


def why(cfg, s):
    """which check a lane count fails"""
    sla = cfg["sla"]
    if s.get("fail"):
        return s["fail"]
    w = []
    if s["tpot_" + sla["tpot_stat"]] > sla["tpot_ms"]:
        w.append("TPOT %s %.2f ms" % (sla["tpot_stat"], s["tpot_" + sla["tpot_stat"]]))
    if s["ttft_" + sla["ttft_stat"]] > sla["ttft_s"]:
        w.append(
            "first token %s %.1f s (requests that waited for KV space %.1f %%)"
            % (
                sla["ttft_stat"],
                s["ttft_" + sla["ttft_stat"]],
                100 * s["kv_wait_share"],
            )
        )
    return "; ".join(w)


def complex_ratio(kp):
    """largest lane count that meets the SLA with one decode engine and kp prefill engines, read from below: the lane count goes
    up in steps of one lane per decode card until the SLA fails for the first time; the last passing step and that first
    failing step are then closed in to two neighbouring lane counts. (Pass / fail is not monotone in the lanes once the
    prefill engines are near saturation: each lane brings its own trace. A bisection over the whole range would land on any
    of the crossings; the first failure from below is the one a ramp-up would meet.) Nothing depends on a starting value."""
    step = CFG["decode"]["ranks"]
    seen = {}

    def ok(L):
        if L not in seen:
            seen[L] = complex_at(CFG, L, kp)
        return not why(CFG, seen[L])

    lo, hi = 0, step
    while ok(hi):
        lo = hi
        hi += step
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return kp, (seen[lo] if lo else None), seen[hi]


def complex_row(cfg, kd, kp, s):
    d = cfg["decode"]
    p = cfg["prefill"]
    g = kd * d["gpus"] + kp * p["gpus"]
    if s.get("fail"):
        return dict(
            mode="complex", kd=kd, kp=kp, gpus=g, lanes=kd * s["lanes"], fail=s["fail"]
        )
    r = dict(
        mode="complex",
        kd=kd,
        kp=kp,
        gpus=g,
        lanes=kd * s["lanes"],
        rate=kd * s["rate"],
        out_tok_s=kd * s["out_tok_s"],
        per_gpu=kd * s["out_tok_s"] / g,
        excess=s["excess_token_avg"],
    )
    for k in (
        "per_card",
        "tpot_p50",
        "tpot_p90",
        "tpot_p99",
        "ttft_mean",
        "ttft_p50",
        "ttft_p90",
        "ttft_p99",
        "rate_per_p_engine",
        "p_util",
        "uncached_mean",
        "recomputed_share",
        "recomputed_token_share",
        "kv_wait_share",
        "beyond_curve_share",
        "osl_mean",
        "off_time",
    ):
        r[k] = s[k]
    return r


def complex_mode(cfg, st1, pool):
    d = cfg["decode"]
    p = cfg["prefill"]
    cand = {}
    if kd_max(cfg) > 1:
        raise SystemExit(
            "the complex mode replays ONE decode engine with a whole number of prefill engines; budget.decode_engines > 1 is not supported yet"
        )
    for kp in range(1, (cfg["budget"]["gpus"] - d["gpus"]) // p["gpus"] + 1):
        cand[kp] = [(1, kp)]
    rows = []
    for kp_, best, nxt in pool.map(complex_ratio, sorted(cand)):
        for kd, kp in cand[kp_]:
            if best is None:
                rows.append(
                    dict(
                        mode="complex",
                        kd=kd,
                        kp=kp,
                        gpus=kd * d["gpus"] + kp * p["gpus"],
                        fail=nxt.get("fail")
                        or "the SLA is not met at any lane count: " + why(cfg, nxt),
                    )
                )
                continue
            r = complex_row(cfg, kd, kp, best)
            r["next_lanes"] = kd * nxt["lanes"]
            r["next_fails"] = why(cfg, nxt)
            rows.append(r)
    good = [r for r in rows if not r.get("fail")]
    return dict(
        mode="complex",
        pick=max(good, key=lambda r: r["per_gpu"]) if good else None,
        rows=rows,
    )


def complex_given(job):
    kd, kp, lanes = job
    if kd != 1:
        return dict(
            mode="complex",
            kd=kd,
            kp=kp,
            gpus=kd * CFG["decode"]["gpus"] + kp * CFG["prefill"]["gpus"],
            lanes=lanes,
            fail="the complex mode replays one decode engine: KD has to be 1",
        )
    return complex_row(CFG, kd, kp, complex_at(CFG, lanes, kp))


def line(r):
    if r is None or r.get("fail"):
        return "  %-8s no answer: %s" % (
            (r or {}).get("mode", ""),
            (r or {}).get("fail"),
        )
    f = lambda v, n=2: "-" if v is None else ("%.*f" % (n, v))
    notes = [
        t
        for t, on in (
            (
                "beyond the last level of the decode curve",
                r.get("beyond_curve") or (r.get("beyond_curve_share") or 0) > 0,
            ),
            ("the decode curve ends below the target", r.get("curve_end")),
            ("below the lowest load of the prefill table", r.get("below_table")),
        )
        if on
    ]
    return (
        "  %-8s P:D %d:%d (%d GPUs)  lanes %s  first token p50 %s s / p90 %s s  TPOT p50 %s / p90 %s ms  %s tok/s = %s per GPU%s"
        % (
            r["mode"],
            r["kp"],
            r["kd"],
            r["gpus"],
            f(r["lanes"], 0),
            f(r["ttft_p50"]),
            f(r["ttft_p90"]),
            f(r["tpot_p50"]),
            f(r["tpot_p90"]),
            f(r["out_tok_s"], 0),
            f(r["per_gpu"], 1),
            ("  [" + "; ".join(notes) + "]") if notes else "",
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("cmd", choices=["stage1", "solve", "at"])
    ap.add_argument("points", nargs="*", help="at: KD,KP,LANES ...")
    ap.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="parallel replays (speed only; never more than MAX_JOBS)",
    )
    a = ap.parse_args()
    a.jobs = max(1, min(a.jobs, MAX_JOBS))
    _init(a.config)
    cfg = CFG
    os.makedirs(cfg["out"], exist_ok=True)
    s1 = os.path.join(cfg["out"], "stage1.json")
    pool = mp.get_context("fork").Pool(a.jobs)
    lock = open(
        LOCK, "w"
    )  # one sizing run at a time on this machine: a second one waits here (its workers idle) instead of doubling the load; taken after the fork so the workers do not hold it
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(
            "another sizing.py run is active on this machine: waiting for it to finish",
            flush=True,
        )
        fcntl.flock(lock, fcntl.LOCK_EX)
    st1 = json.load(open(s1)) if os.path.exists(s1) else None
    if (
        a.cmd == "stage1" or st1 is None or st1.get("key") != stage1_key(cfg)
    ):  # a stage-1 file made with other inputs is not reused
        st1 = stage1(cfg, pool)
        json.dump(st1, open(s1, "w"), indent=1)
        for b in sorted(st1["levels"], key=int):
            s = st1["levels"][b]
            print(
                "level %2s per card: %4d lanes (per card %.3f), %.2f req/s, output %.0f, time between requests %.1f s, uncached %.0f per request, mean context in decode %.0f"
                % (
                    b,
                    s["lanes"],
                    s["per_card"],
                    s["rate"],
                    s["osl_mean"],
                    s["off_time"],
                    s["uncached_mean"],
                    s["ctx_in_decode"],
                )
            )
    if a.cmd == "stage1":
        return
    if TABLE is None:
        raise SystemExit("no prefill table at %s" % cfg["prefill"]["table_file"])
    if cfg["decode"]["curve"] is None:
        raise SystemExit("no decode curve at %s" % cfg["decode"]["curve_file"])
    st1 = json.load(open(s1))
    sla = cfg["sla"]
    h = cfg["prefill"]["cache_hit_rate"]
    print(
        "simple mode: prefix-cache hit rate %s"
        % (
            "%.2f %% (prefill.cache_hit_rate): uncached tokens per request = mean input length x %.4f"
            % (100 * h, 1 - h)
            if h is not None
            else "not configured: uncached tokens per request from the replay with a cache that loses nothing"
        )
    )
    print("rules replayed by the complex mode:")
    for k, v in cfg["ident"]["rules"].items():
        print("  %-19s %s" % (k, v))
    if a.cmd == "solve":
        res = dict(
            inputs=cfg["ident"],
            simple=simple(cfg, st1),
            complex=complex_mode(cfg, st1, pool),
        )
        json.dump(res, open(os.path.join(cfg["out"], "solve.json"), "w"), indent=1)
        print(
            "SLA: TPOT %s <= %g ms, first token %s <= %g s; budget %d GPUs, %d decode engine(s)"
            % (
                sla["tpot_stat"],
                sla["tpot_ms"],
                sla["ttft_stat"],
                sla["ttft_s"],
                cfg["budget"]["gpus"],
                cfg["budget"]["decode_engines"],
            )
        )
        for m in ("simple", "complex"):
            r = res[m]
            print(
                line(
                    r.get("pick")
                    or dict(
                        mode=m, fail=r.get("fail") or "no configuration meets the SLA"
                    )
                )
            )
    else:
        pts = [tuple(int(v) for v in x.split(",")) for x in a.points]
        cx = pool.map(complex_given, pts)
        out = []
        for (kd, kp, lanes), c in zip(pts, cx):
            s = simple_at(cfg, st1, kd, kp, lanes)
            out.append(dict(point=[kd, kp, lanes], simple=s, complex=c))
            print("P:D %d:%d, %d lanes" % (kp, kd, lanes))
            print(line(s))
            print(line(c))
        json.dump(
            dict(inputs=cfg["ident"], points=out),
            open(os.path.join(cfg["out"], "at.json"), "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
