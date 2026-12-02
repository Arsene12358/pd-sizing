#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: replays the benchmark client lane by lane against a model of the prefill engines, the router and the decode cards.
# Replace for your environment: every rule in it belongs to this stack: the client's rules (aiperf 0.13.0), prefill scheduling, the prefix-cache / checkpoint rule, the router's placement, decode admission.
"""Replay of the AgentX client (aiperf 0.13.0 rules) against a serving model reduced to what the sizing needs.

Client side: the rules of dryrun/sim_h_aip13b.py, copied unchanged (lanes, start point of every lane, primers, gaps counted
from the real completion of the predecessor, sub-agent spawn groups and join gates). Nothing here is tuned: the rules are
the client's, the numbers are the client configuration (seed, start window, duration) and the dataset.

Serving side (new, this is all of it):
  * prefill = ideal (first token at once, stage 1) or engines that work in rounds (complex mode, server["p_engine"]):
    a stream is bound to one prefill engine at its first request (in turn, the session-aware router); an engine runs at most
    max_running requests (launch line), the others wait in arrival order; one round is one forward of at most `chunk`
    uncached tokens in all (launch line: --chunked-prefill-size), and it lasts (its tokens) / tps(c), c = requests inside the
    engine, tps(c) = the token throughput the prefill single stress measured with c requests inside (linear between its
    levels, flat above the last, in proportion below the first). Which requests a forward takes is the engine's schedule
    policy (server["p_engine"]["rule"], from the configuration: first come first served, or shortest-prefill-first with its
    aging factor; see PEngine). The first token is at the end of the round that holds the request's last block, plus the
    hand-over time of the prefill table when it has one (KV hand-over to the decode engine + the first decode step). An engine keeps the state checkpoints of the state_slots // 2 streams it served most recently
    (host-only checkpoints: a stream holds two slots; state_slots from the boot log): a stream that fell out has its next
    prompt computed whole.
  * decode rank: bound at arrival to the rank with the fewest requests in flight (router rule least_in_flight; among equally
    loaded ranks the first one from a random start, as the router does); a request needs prompt + reserve tokens of that rank's KV pool and waits in arrival order when there is no
    room (pool and reserve come from the boot log / launch line; pool None = no limit).
  * a card runs at most max_per_card requests at once (launch line); a request beyond that waits for a slot on its card.
  * decode speed: every request in decode on an engine advances at the same token rate 1 / TPOT, and TPOT follows the state:
    TPOT = curve(mean requests per card) + alpha x (busiest card - mean), curve and alpha from the decode single stress;
    or a fixed TPOT (stage 1: the target). Requests leave when their output length is reached. No iteration is needed.
"""

import collections, hashlib, heapq, json, random, sys
import numpy as np

# what the caller has to give for the client (no defaults here: they are the test definition):
#   wall        seconds of profiling (--benchmark-duration)
#   seed, start_min, start_max   --random-seed, --trajectory-start-min-ratio / -max-ratio
#   warmup_req  warm-up requests per lane after the primers (0 in aiperf 0.13.0's scenario), idle_cap = per-trace idle cap in s (the scenario forbids one: 1e9)
#   grace       seconds after the window in which a request started inside it still counts (aiperf's records end about 30 s after the window)
#   tail        seconds aiperf adds to the window when it divides for its throughput numbers (window + 40 s in every run)
CLIENT_LAG = (
    0.0  # 复盘（2026-11-30）加的开关：D 解码完到客户端收到之间的固定延迟，秒；0 = 原样
)
# 复盘（2026-11-30，kvcache README 8.2 的请求）加的开关，全为 False 时和 dly/ 逐位一样：
STORE_LATEST_ONLY = False  # 延迟写开着时，共享存储里只有每条流最新那一轮的状态读得到（kvcache 按补丁文件头“superseded state never reaches the store”的读法）；立即写进去的不受限
FORK_ROUTE = False  # 主对话分叉（fa* 流）的请求去它 main 流那台 P
NO_DELAY_MAIN = False  # main 流的状态不延迟，和页一起写进存储
WRITE_ON_FREE = False  # 状态被每路上限释放时，若还没写进存储，先补写
L3_STATS = {"bytes": 0.0}  # 本次回放写进存储的字节（页 + 状态）
EARLY_SLOT_EXTRA = 8  # 12-01 加：早分配时一张卡最多占 名额 + 这么多个位置（引擎的 extra slots，fx1 / fx2 是 24 + 8）；在解的仍不超过名额
P_EXTRA_LAT = 0.0  # 12-01 21:xx 加（总控要，分块 8,192）：每条请求算完以后在 P 里多待这么多秒才交给 D（P 不因此变慢；这段时间它照旧占着 D 上预留的位置和 KV）。0 = 原样
OVL_HOLD_STEP = False  # 12-01 晚加（总控要）：True = overlap 下结束的请求在 D 上多占一步名额（它那一行已经在发出去的下一步里），这一步之后才腾位；TPOT 照结束时刻算，不受影响
EARLY_SLOT = False  # 12-01 加（lag2）：True = D 的位置（每卡名额）在 KV 留位那一刻就占（现在引擎的做法：请求一到就留），P 算完才开始解；False = 原样，名额只在开始解时才占（相当于“晚分配”）
FREE_DROPS_HOST = False  # 12-01 加（lag2 副本，给 WRITE_ON_FREE 用）：True = 被每路上限释放（freed）的那一轮状态不再算在主机层里（原样只按流是否还在主机 LRU 判，同一条流早先各轮的状态都算在）
L3_STATE_SCALE = 1.0  # 12-01 加（lag2 副本）：状态写进存储时按这个倍数记字节，只改容量账（读回时间不变）；用来扫状态写入比例。1.0 = 原样
CACHE_AWARE_TH = None  # 复盘（总控 11-30）：路由器 cache_aware。None = 原样（每条流第一个请求轮流分 P，之后粘住）。整数 = 门槛：每个请求都去“路由器记得的前缀最长”的那台 P；
# 最长前缀不到门槛就按 P 的在途请求数取最少的那台；没有会话粘性。路由器记得的前缀 = 这棵树里已经发到那台 P 的请求留下的续接点深度
# （Kc、Kt）和共享前缀 S（Sv 的提供者）。不同路之间（同一条 trace 被几路回放）的共享前缀回放里没有，这是这条规则最大的缺口。
CA_TRACE_PREFIX = False  # 复盘：给上面的缺口定界。True = 同一条 trace 的各棵树（不同的路）共用一段 >= 门槛的系统 / 工具前缀（aiperf 按 (trace id, hash id) 合成，标记插在第一轮 user 之前），
# 所以在树内没有 >= 门槛的前缀时，请求去这条 trace 上一次发去的那台 P。是上界：子 agent 的系统提示其实不同，这里也算成相同。
CLIENT_KEYS = (
    "wall",
    "seed",
    "start_min",
    "start_max",
    "warmup_req",
    "idle_cap",
    "grace",
    "tail",
)

# newstack case: which prefix-cache rule decides a request's uncached tokens (the chain file must carry S and K per request,
# code/dryrun/weka_chains_ckpt.py). S = longest prefix shared with any earlier request, K = deepest usable state checkpoint.
#   A   the example's rule unchanged: cached = max(cached_prev, cached_any); a stream whose checkpoint fell out of its prefill
#       engine's list (state_slots // 2 streams) has its next prompt computed whole
#   A2  the same list, but a request resumes only at a checkpoint: cached = K
#   B   nothing is lost (a third tier keeps every page and checkpoint): cached = K
#   C   B, and every fork point has a checkpoint too: cached = S cut down to the 256-token grid (and short of the prompt's end)
CACHE_RULE = "A"

# Checkpoints decided at run time (needs Kc per request: every checkpoint on the prompt's path with the requests that leave it).
# A request entering its prefill engine resumes at the deepest checkpoint whose provider
#   M1  ran in this replay (a warm-up primer or a timed request) and finished its prefill before now
#   M2  ran on the same prefill engine (the cache is per engine; streams are bound to engines one by one, the router rule)
#   and, while the engine keeps a list of streams (state_slots), whose stream is still on that engine's list.
# M3: the client puts one cache-bust marker per tree, shared by the root and all its children (docs/client_rules.md 8.5), so a
#   child's first request is not computed whole by rule; whatever it can resume from is decided by the checkpoints above.
DYN_CKPT = False
SAME_ENGINE = False
NO_CHILD_COLD = False
# KV capacity of one prefill engine (tokens) and least-recently-used eviction; None = nothing is evicted. The host tier is written
# through (whatever is on the GPU is also on the host), so the distinct capacity is about the host tier. A stream's footprint is
# its latest prompt minus the prefix it resumed from another stream's checkpoint (counted there); evicting a stream's KV takes its
# checkpoints with it. Shared prefixes between streams are otherwise not merged (assumption).
KV_CAP = None
# Storage tier (round 5, the new stack; handover_e2e_20261128.md section 5): one tier per prefill engine on its node's disk, written
# through when a request's prefill is done (the KV pages it computed and its state checkpoint), oldest WRITTEN first out when full (a hit
# does not refresh a file, a prefix read back is not written again). A checkpoint or a KV prefix the host tier has lost is read back
# from it if still there; a stream's KV prefix is there while the pages written first under it (when the stream was last computed
# whole, or the stream it branched from was) are still there. Read-back time: interpolated in bytes between the probe's points, in
# proportion below the first; the engine computes other requests meanwhile (assumption: not measured separately).
#   None or dict(cap_bytes, high, low, kv_bytes_per_token, ckpt_bytes, probe=[(tokens read back, seconds)],
#   shared (one store for all prefill engines), retention_s (kept that long after the write instead of by bytes), stores_checkpoints,
#   refresh_on_read (kept by time only: a read renews what it read), visible_after_s (a write becomes readable from the store that long after it)); cap_bytes = the whole engine's
#   bytes at which the binding pipeline stage reaches its own limit (each stage has its own; a prefix is usable only while every stage has it)
L3 = None
# Per-request acceptance (round 5): None = the curve is TPOT at a pinned acceptance length (tokens per curve unit). Else the curve is
# the time of one decode STEP and every request advances by its own tokens per step, drawn once per request from the measured
# requests with the same output-length group: dict(bins=[dict(lo, hi, values)]) (code/acc_bins.py). A fixed TPOT (stage 1) stays per token.
ACC = None
# The client's --burst-phase-starts (pin4 what-ifs, 2026-11-29): True = every lane's FIRST profiling request fires at the window start (its other waiting streams keep their distance to it) instead of at its recorded offset. The primers already all fire at once here.
BURST = False
# The engine's order of work (2026-11-29, read in disaggregation/prefill.py and arg_groups: allocation policy "early", optimistic prefill off and refused for pp_size > 1):
# True = a prefill engine starts a request only after its decode card has reserved the request's KV room; the prefix lookup happens then, not at arrival.
# False = the case's own replay: prefill starts at arrival whether or not the card has room.
GATE_P = False
# Proposed engine rule (e2e session, 2026-11-29, not in the engine yet): True = a request computed whole (no reused state) whose prompt has
# at least 6,144 tokens also leaves one state at T = floor((L - 2048) / 4096) x 4096, besides the usual one at the last 256-point below
# its end. The dataset then needs the field Kt per request (kt/make_kt.py): those points on the prompt's path with the requests that
# would leave them. A later prompt resumes there when the provider ran, finished, was computed whole, and its state is still held
# (same conditions as for a usual checkpoint). The extra state is written to the store too (one more checkpoint's bytes).
COLD_T = False
# Draft engine rule (kernel session, 2026-11-29, under review): N = a request's state is written to the store LATE. Its KV pages go to
# the store when its prefill is done, as today. Its state(s) wait until the engine has handed N more tokens to the store (the engine's
# clock = the uncached tokens it computed and wrote); they are written then only if the request is still the latest one of its stream
# that published AND the stream is still in the engine's host tier. Otherwise they are never written. Nothing is deleted from the
# store: KV pages and written states leave oldest first, as today. None = today's rule (state written with the pages).
L3_DELAY_TOKENS = None
# With the delay: the engine frees the host state of a stream's request k when request k + 2 of that stream publishes (per-path cap;
# request k + 1, which resumed from it, holds it across its own insert), so a state still waiting then is never written -- unless the
# node is a fork: another stream's request took that state on the SAME engine before. (Kernel session's package, 2026-11-29 22:32.)
# Design under check (kernel session): True = every request of every stream of a lane goes to the prefill engine of the lane's first
# request (the router keys the session on the lane's own mark); lanes go to the engines in turn. False = streams go in turn (today).
LANE_ROUTE = False


def cached_tokens(q):
    if CACHE_RULE == "A" or "K" not in q:
        return min(q["isl"], max(q.get("cached_prev", 0), q.get("cached_any", 0)))
    if CACHE_RULE in ("A2", "B"):
        return q["K"]
    return (min(q["S"], q["isl"] - 1) // 256) * 256


class PEngine:
    """one prefill engine working in rounds. levels = [(requests inside, uncached tokens per second)] from the prefill single
    stress. A round = one prefill forward of at most `chunk` uncached tokens in total (--chunked-prefill-size is the budget of
    one forward shared by all requests in it: srt/managers/schedule_policy.py, PrefillAdder.rem_chunk_tokens); it lasts
    (tokens in the forward) / tps(requests inside the engine). A request has its first token at the end of the round that
    holds its last tokens. Which requests a forward takes is the engine's schedule policy (launch line):
      fcfs   arrival order (the engine default; the policy the prefill single stress ran with)
      spf    --schedule-policy shortest-prefill-first with --shortest-prefill-aging-factor a (schedule_policy.py, calc_priority
             and _select_prefill_admission): the waiting requests are sorted by rank = uncached tokens + output length
             - a x (tokens the engine has prefilled since the request arrived), ties by arrival; a request that fits the
             rest of the budget goes in whole; the first one that does not fit is cut to the rest of the budget and becomes
             THE request between chunks (only one at a time), and the forward is closed (no looking further down the
             queue); the request between chunks goes first in every later forward, after leaving room for waiting requests
             whose rank is below its own; a forward holds at most `batch` requests (max running requests // pipeline
             stages). Not modelled: the page rounding of the charges, the duplicate-cold-prefix rule, the pipeline depth.
    handover = [(requests inside, seconds)] from the full-stack prefill single stress, or None: the time between the end of a
    request's last forward and its first token (KV hand-over to the decode engine + the first decode step); read at the number
    of requests inside when the forward started, linear between levels, flat outside them.
      each   every running request one block of at most `chunk` tokens per round (the first reading of the launch flag,
             refuted by the single stress; kept for pcheck.py only)"""

    def __init__(
        self, levels, max_running, chunk, rule, aging=None, batch=None, handover=None
    ):
        self.lv = sorted((float(c), float(v)) for c, v in levels)
        self.cap = max_running
        self.chunk = chunk
        self.rule = rule
        self.aging = aging
        self.batch = batch
        self.ho = (
            sorted((float(c), float(v)) for c, v in handover) if handover else None
        )
        self.inside = 0
        self.run = []
        self.wait = []
        self.blocks = None
        self.T = 0.0
        self.n = 0
        self.mid = None
        self.cur = None
        self.newmid = None
        if rule == "spf" and (aging is None or not batch):
            raise ValueError(
                "the shortest-prefill-first policy needs the aging factor and the requests per forward"
            )

    def tps(self, c):
        lv = self.lv
        if c <= lv[0][0]:
            return lv[0][1] * c / lv[0][0]
        if c >= lv[-1][0]:
            return lv[-1][1]
        (x0, y0), (x1, y1) = next(
            (p, q) for p, q in zip(lv, lv[1:]) if p[0] <= c <= q[0]
        )
        return y0 + (y1 - y0) * (c - x0) / (x1 - x0)

    def handover(self):
        """seconds from the end of the forward that just ended to the first token of a request that finished in it"""
        ho = self.ho
        if not ho:
            return 0.0
        c = self.inside
        if c <= ho[0][0]:
            return ho[0][1]
        if c >= ho[-1][0]:
            return ho[-1][1]
        (x0, y0), (x1, y1) = next(
            (p, q) for p, q in zip(ho, ho[1:]) if p[0] <= c <= q[0]
        )
        return y0 + (y1 - y0) * (c - x0) / (x1 - x0)

    def add(self, key, tokens, osl=0):
        self.n += 1
        self.wait.append(
            [key, max(1, int(tokens)), osl, self.T, self.n]
        )  # [key, uncached tokens left, output length, engine token count at arrival, arrival number]

    def start_round(self):
        """fix this round's forward; seconds the round lasts, None when the engine is empty or mid-round"""
        if self.blocks is not None:
            return None
        if self.rule == "spf":
            return self._start_spf()
        while self.wait and len(self.run) < self.cap:
            self.run.append(self.wait.pop(0))
        if not self.run:
            return None
        if self.rule == "each":
            self.blocks = [min(self.chunk, x[1]) for x in self.run]
        else:
            left = self.chunk
            self.blocks = []
            for x in self.run:
                b = min(left, x[1])
                self.blocks.append(b)
                left -= b
        self.inside = len(self.run)
        return sum(self.blocks) / self.tps(len(self.run))

    def _start_spf(self):
        q = self.wait
        C = self.mid
        if not q and C is None:
            return None
        a = self.aging
        T = self.T
        rank = lambda x: x[1] + x[2] - a * (T - x[3])
        q.sort(key=lambda x: (rank(x), x[4]))
        left = self.chunk
        cur = []
        inside = len(q) + (1 if C is not None else 0)
        free = C is None
        if C is not None:
            rc = C[1] - a * (T - C[3])
            res = 0
            for x in q:  # room for the waiting requests that rank before the request between chunks
                if rank(x) < rc and res + x[1] <= left and len(cur) + 1 < self.batch:
                    res += x[1]
                else:
                    break
            b = min(C[1], left - res)
            if b > 0:
                cur.append((C, b))
                left -= b
            free = b >= C[1]  # it ends in this forward: another request may be cut
        newmid = None
        for x in q:
            if left <= 0 or len(cur) >= self.batch:
                break
            if x[1] <= left:
                cur.append((x, x[1]))
                left -= x[1]
            elif free:
                cur.append((x, left))
                left = 0
                newmid = x
                break
            else:
                break
        self.cur = cur
        self.newmid = newmid
        self.blocks = [b for _, b in cur]
        self.inside = inside
        return sum(self.blocks) / self.tps(inside)

    def end_round(self):
        """keys of the requests whose last tokens were in the round that just ended"""
        if self.rule == "spf":
            done = []
            took = set()
            for x, b in self.cur:
                x[1] -= b
                took.add(x[4])
                if x[1] <= 0:
                    done.append(x[0])
            self.wait = [x for x in self.wait if x[4] not in took]
            if self.mid is not None and self.mid[1] <= 0:
                self.mid = None
            if self.newmid is not None:
                self.mid = self.newmid
            self.T += sum(self.blocks)
            self.blocks = None
            self.cur = None
            self.newmid = None
            return done
        done = []
        keep = []
        for x, b in zip(self.run, self.blocks):
            x[1] -= b
            (keep if x[1] > 0 else done).append(x)
        self.run = keep
        self.T += sum(self.blocks)
        self.blocks = None
        return [x[0] for x in done]


def unit(seed, key):
    """deterministic number in [0, 1) for one request"""
    return (
        int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big")
        / 2.0**64
    )


def replay(DATA, lanes, server, client):
    wall, seed, start_min, start_max, warmup_req, idle_cap, grace, tail = (
        client[k] for k in CLIENT_KEYS
    )
    ranks = server["ranks"]
    engines = server.get("engines", 1)
    NR = ranks * engines
    pool = server.get("pool") or float("inf")
    reserve = server.get("reserve", 0)
    fixed = server.get("tpot_ms")
    curve = sorted(tuple(p) for p in (server.get("curve") or []))
    alpha = server.get("alpha", 0.0)
    p_delay = server.get("p_delay")
    cap = server.get("max_per_card") or float("inf")
    tie = random.Random(seed)
    pe = server.get("p_engine")
    PE = (
        [
            PEngine(
                pe["levels"],
                pe["max_running"],
                pe["chunk"],
                pe["rule"],
                pe.get("aging"),
                pe.get("batch"),
                pe.get("handover"),
            )
            for _ in range(pe["kp"])
        ]
        if pe
        else []
    )
    trace_eng = {}
    p_inflight = [0] * (len(PE) if PE else 0)
    p_of = {}
    p_seen = set()
    p_lru = [collections.OrderedDict() for _ in PE]
    kv_lru = [collections.OrderedDict() for _ in PE]
    kv_tot = [0] * len(PE)
    kv_base = {}
    p_keep = (pe["state_slots"] // 2) if pe and pe.get("state_slots") else None
    NS = 1 if (L3 or {}).get("shared") else len(PE)
    sidx = lambda e: (
        0 if NS == 1 else e
    )  # stores: one shared by all prefill engines, or one per engine
    l3q = [collections.deque() for _ in range(NS)]
    l3tot = [0.0] * NS
    l3gone = [float("-inf")] * NS
    l3first = [None] * NS
    l3log = []
    origin = {}
    kv_peak = [0] * len(PE)
    if L3:
        kvb, ckb = L3["kv_bytes_per_token"], L3["ckpt_bytes"]
        probe = sorted((tok * kvb + ckb, s) for tok, s in L3["probe"])
        L3_CK = L3.get("stores_checkpoints", True)
        L3_R = L3.get(
            "retention_s"
        )  # retention_s: kept that long after its write (by write time), else by bytes
        l3own = [None] * NS
        l3clk = [0] * len(PE)
        l3pend = [collections.deque() for _ in PE]
        l3last = {}
        if (
            L3_R is None and L3.get("prefill_bytes")
        ):  # the store starts holding this much from an earlier run, of no use to this one, older than anything written here
            for s_ in range(NS):
                for i in range(1000):
                    l3q[s_].append((-1e7 + i, L3["prefill_bytes"] / 1000))
                l3tot[s_] += L3["prefill_bytes"]

    def l3_has(e, tw):
        """is what was written at tw still in the store engine e reads"""
        if not L3 or tw is None:
            return False
        return (t - tw <= L3_R) if L3_R is not None else tw > l3gone[sidx(e)]

    def l3_read_s(nbytes):
        if nbytes <= 0:
            return 0.0
        if nbytes <= probe[0][0]:
            return probe[0][1] * nbytes / probe[0][0]
        if nbytes >= probe[-1][0]:
            (x0, y0), (x1, y1) = probe[-2], probe[-1]
        else:
            (x0, y0), (x1, y1) = next(
                (p, q) for p, q in zip(probe, probe[1:]) if p[0] <= nbytes <= q[0]
            )
        return y0 + (y1 - y0) * (nbytes - x0) / (x1 - x0)

    def l3_write(e, r):
        """r's prefill is done: its computed pages and its checkpoint go to the engine's storage tier; the oldest files go when it is full"""
        if r.get("whole", r["miss"] >= r["isl"]):
            origin[(r["tree"], r["stream"])] = t
        r["t_wr"] = t
        T_ck_ = trees[r["tree"]].setdefault("tree_ckpts", [])
        end_d_ = (r["isl"] // 256) * 256
        if end_d_ >= 256:
            T_ck_.append((end_d_, r["id"], False))
        if (
            COLD_T
            and r.get("whole", r["miss"] >= r["isl"])
            and r["isl"] >= 6144
            and r.get("real_tck", 0) >= 256
        ):
            T_ck_.append((r["real_tck"], r["id"], True))
        if not L3 or L3_R is not None:
            return
        eng = e
        e = sidx(e)
        sb = ckb if L3_CK else 0
        if (
            COLD_T
            and L3_CK
            and r["isl"] >= 6144
            and r.get("whole", r["miss"] >= r["isl"])
        ):
            sb += ckb  # the extra state of a cold multi-chunk request
        if L3_DELAY_TOKENS is None:
            b = r["miss"] * kvb + sb * L3_STATE_SCALE
            r["t_ck"] = t
            r["persist"] = True
            l3q[e].append((t, b))
            l3tot[e] += b
            L3_STATS["bytes"] += b
        else:
            now_ck = NO_DELAY_MAIN and r["stream"] == "main"
            b = r["miss"] * kvb + (sb * L3_STATE_SCALE if now_ck else 0)
            l3q[e].append((t, b))
            l3tot[e] += b
            L3_STATS["bytes"] += (
                b  # the pages now (复盘：NO_DELAY_MAIN 时 main 流的状态也现在写)
            )
            if now_ck:
                r["t_ck"] = t
                r["persist"] = True
            hist_ = l3last.setdefault((r["tree"], r["stream"]), [])
            if len(hist_) >= 2 and not hist_[-2].get("forked"):
                q0 = hist_[-2]
                q0["freed"] = (
                    True  # the per-path cap frees a turn's state TWO inserts later (the request that resumed from it holds it across its own insert); a fork node keeps its state
                )
                if (
                    WRITE_ON_FREE
                    and q0.get("t_ck") is None
                    and q0.get("sb_pend", 0) > 0
                ):  # 复盘：释放前补写
                    e0 = sidx(q0["engine"])
                    sbs = q0["sb_pend"] * L3_STATE_SCALE
                    l3q[e0].append((t, sbs))
                    l3tot[e0] += sbs
                    L3_STATS["bytes"] += sbs
                    q0["t_ck"] = t
                    q0["persist"] = True
            hist_.append(r)
            del hist_[:-2]
            l3clk[eng] += r["miss"]
            if not now_ck:
                r["sb_pend"] = sb
                l3pend[eng].append((l3clk[eng] + L3_DELAY_TOKENS, r, sb))
            while (
                l3pend[eng] and l3pend[eng][0][0] <= l3clk[eng]
            ):  # states whose wait is over: written if still the stream's latest and still held on the host
                _, q_, sb_ = l3pend[eng].popleft()
                qk = (q_["tree"], q_["stream"])
                if (
                    sb_ > 0
                    and q_.get("t_ck") is None
                    and not q_.get("freed")
                    and (p_keep is None or qk in p_lru[eng])
                ):
                    l3q[e].append((t, sb_ * L3_STATE_SCALE))
                    l3tot[e] += sb_ * L3_STATE_SCALE
                    L3_STATS["bytes"] += sb_ * L3_STATE_SCALE
                    q_["t_ck"] = t
                    q_["ck_bytes"] = sb_
        if (
            l3tot[e] > L3["high"] * L3["cap_bytes"]
        ):  # above the high mark: oldest written first, down to the low mark
            if l3first[e] is None:
                l3first[e] = t
            while l3tot[e] > L3["low"] * L3["cap_bytes"] and len(l3q[e]) > 1:
                tw, b = l3q[e].popleft()
                l3tot[e] -= b
                l3gone[e] = tw
                if tw >= 0 and l3own[e] is None:
                    l3own[e] = t  # first eviction of something written in this run
        l3log.append(
            (t, e, l3tot[e])
        )  # 12-01 加（lag2）：每次写完（含淘汰后）的存储字节，算窗口末用量

    ids = [tr["id"] for tr in DATA]
    by_id = {tr["id"]: tr for tr in DATA}

    # ---------- dataset -> tree DAGs (client rules, copied from dryrun/sim_h_aip13b.py) ----------
    def t_star(trace, lane):
        starts = [q["t"] for ch in trace["chains"] for q in ch] + [
            x["t"] for s in trace["subagents"] for x in s["inner"]
        ]
        lo_, hi_ = min(starts), max(starts)
        lo = lo_ + start_min * (hi_ - lo_)
        hi = lo_ + start_max * (hi_ - lo_)
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"{seed}:{trace['id']}:{lane}".encode()).digest()[:8],
                "big",
            )
        )
        return float(lo if hi == lo else rng.uniform(lo, hi))

    tree_seq = 0

    def make_tree(trace, lane, tstar):
        nonlocal tree_seq
        tree_seq += 1
        root = f"{trace['id'][:8]}#L{lane}#{tree_seq}"
        main = (
            sorted(trace["chains"][0], key=lambda q: q["t"]) if trace["chains"] else []
        )
        streams = [("main", main)] + [
            (f"fa{i}", sorted(ch, key=lambda q: q["t"]))
            for i, ch in enumerate(trace["chains"][1:])
        ]
        streams += [
            (f"sa{i}", s["inner"])
            for i, s in enumerate(trace["subagents"])
            if s["inner"]
        ]
        spawn_t = {"main": None}
        for i, ch in enumerate(trace["chains"][1:]):
            spawn_t[f"fa{i}"] = (
                min(q["t"] for q in ch),
                min(q["outer"] for q in ch),
                max(q["t"] + q["api"] for q in ch),
            )
        for i, s in enumerate(trace["subagents"]):
            if s["inner"]:
                spawn_t[f"sa{i}"] = (
                    s["t"],
                    s["outer"],
                    s["t"] + (s["duration_ms"] or 0) / 1000.0
                    if s.get("duration_ms")
                    else max(x["t"] + x["api"] for x in s["inner"]),
                )
        reqs_out = []

        def rid(sname, k):
            return f"{root}/{sname}/{k}"

        def rec(q, sname, k, primer=False):
            cached = 0 if primer else cached_tokens(q)
            return dict(
                id=rid(sname, k) + ("p" if primer else ""),
                stream=sname,
                k=k,
                isl=q["isl"],
                osl=1 if primer else max(1, q["osl"] or 1),
                miss=q["isl"] if primer else q["isl"] - cached,
                cold=primer,
                kind="first",
                gap=0.0,
                prereqs=[],
                rec_t=q["t"],
                rec_api=q["api"],
                primer=primer,
                S=q.get("S"),
                K=q.get("K"),
                Kc=q.get("Kc"),
                Kt=q.get("Kt"),
                Sv=q.get("Sv"),
                cp=q.get("cached_prev", 0),
                ca=q.get("cached_any", 0),
            )

        plan = {}
        for sname, rs in streams:
            if not rs:
                continue
            plan[sname] = (
                0
                if tstar is None
                else next((k for k, q in enumerate(rs) if q["t"] >= tstar), len(rs))
            )

        def spawning_main_idx(outer):
            cand = [k for k, q in enumerate(main) if q["outer"] < outer]
            return max(cand) if cand else (0 if main else None)

        def join_main_idx(end_t):
            for k, q in enumerate(main):
                if q["t"] >= end_t - 1e-6:
                    return k
            return None

        grp_start = {}
        grp_of = {}
        for sname in spawn_t:
            if sname == "main":
                continue
            st_t, st_outer, end_t = spawn_t[sname]
            key = (sname[:2], spawning_main_idx(st_outer), join_main_idx(end_t))
            grp_of[sname] = key
            grp_start[key] = min(grp_start.get(key, st_t), st_t)
        for i, sx in enumerate(trace["subagents"]):
            if not sx["inner"]:
                end_x = sx["t"] + (sx["duration_ms"] or 0) / 1000.0
                key = ("sa", spawning_main_idx(sx["outer"]), join_main_idx(end_x))
                if key in grp_start:
                    grp_start[key] = min(grp_start[key], sx["t"])
        built = {}
        child_mode = {}
        for sname, rs in streams:
            if sname not in plan:
                continue
            k0 = plan[sname]
            if sname != "main":
                st_t, st_outer, end_t = spawn_t[sname]
                pk = spawning_main_idx(st_outer)
                if tstar is not None and (
                    st_t <= tstar or (pk is not None and main and main[pk]["t"] < tstar)
                ):
                    if k0 >= len(rs):
                        child_mode[sname] = None
                        continue
                    child_mode[sname] = ("live",)
                else:
                    if pk is None:
                        child_mode[sname] = None
                        continue
                    k0 = 0
                    par = main[pk]
                    gs = grp_start[grp_of[sname]]
                    if gs < par["t"] + par["api"] - 1e-6:
                        child_mode[sname] = (
                            "future",
                            pk,
                            "after_start",
                            max(0.0, rs[0]["t"] - par["t"]),
                        )
                    else:
                        child_mode[sname] = (
                            "future",
                            pk,
                            "after_end",
                            max(0.0, rs[0]["t"] - gs),
                        )
            else:
                if k0 >= len(rs):
                    built[sname] = []
                    continue
            init_caps_ = []
            ic_ = 0
            for kk_, qq_ in enumerate(rs):
                cp_ = qq_.get("cached_prev") or 0
                if kk_ == 0 or cp_ == 0 or cp_ < rs[kk_ - 1]["isl"] - 2048:
                    ic_ = qq_["isl"]
                else:
                    ic_ = min(ic_, cp_)
                init_caps_.append((ic_ // 256) * 256)
            seq_ = []
            if k0 >= 1 and (sname == "main" or child_mode[sname][0] == "live"):
                rp_ = rec(rs[k0 - 1], sname, k0 - 1, primer=True)
                rp_["init_cap"] = init_caps_[k0 - 1]
                seq_.append(rp_)
            for k in range(k0, len(rs)):
                r = rec(rs[k], sname, k)
                r["init_cap"] = init_caps_[k]
                if seq_:
                    prev = seq_[-1]
                    r["prereqs"] = [prev["id"]]
                    r["kind"] = "after_end"
                    r["gap"] = (
                        0.0
                        if prev["primer"]
                        else max(0.0, rs[k]["t"] - (rs[k - 1]["t"] + rs[k - 1]["api"]))
                    )
                seq_.append(r)
            if not seq_:
                continue
            if (
                seq_[0]["kind"] == "first"
                and not seq_[0]["primer"]
                and (tstar is None or k0 == 0)
                and not (NO_CHILD_COLD and sname != "main")
            ):
                seq_[0]["cold"] = True
                seq_[0]["miss"] = seq_[0]["isl"]
            built[sname] = seq_
        if "main" not in built:
            built["main"] = []
        main_ids = {r["k"]: r["id"] for r in built["main"] if not r["primer"]}
        for sname, mode in child_mode.items():
            if (
                mode is None
                or mode[0] != "future"
                or sname not in built
                or not built[sname]
            ):
                continue
            _, pk, kind, gap = mode
            if pk in main_ids:
                first = built[sname][0]
                first["prereqs"] = [main_ids[pk]]
                first["kind"] = kind
                first["gap"] = gap
                first["child_first"] = True
            else:
                del built[sname]
        for sname, mode in child_mode.items():
            if mode is None or sname not in built or not built[sname]:
                continue
            jk = join_main_idx(spawn_t[sname][2])
            if jk is None or jk not in main_ids:
                continue
            m = next(r for r in built["main"] if not r["primer"] and r["k"] == jk)
            if m["kind"] in ("after_end", "join"):
                m["kind"] = "join"
                m.setdefault("main_prev", m["prereqs"][0])
                m["prereqs"].append(built[sname][-1]["id"])
        for sname, seq_ in built.items():
            reqs_out += seq_
        for r in reqs_out:
            r["tree"] = root
            r["lane"] = lane
        return dict(
            root=root,
            lane=lane,
            requests=reqs_out,
            tstar=tstar,
            origin=(
                tstar
                if tstar is not None
                else min(q["t"] for ch in trace["chains"] for q in ch)
            ),
        )

    # ---------- state ----------
    t = 0.0
    ev = []
    seq = 0
    reqs = {}
    trees = {}
    phase = "primer"
    T_p = None
    lane_adm = [0] * lanes
    deferred = []
    draw = [lanes]
    cnt = [0] * NR
    used = [0] * NR
    kvq = [[] for _ in range(NR)]
    runq = [[] for _ in range(NR)]
    held = [0] * NR
    E = [
        dict(tau=0.0, t_last=0.0, rate=0.0, heap=[], ver=0, dec=[0] * ranks)
        for _ in range(engines)
    ]
    clog = [[] for _ in range(engines)]
    kvlog = []  # (time, counts per rank of the engine) / (time, rank, tokens held)

    def push(time, typ, pl):
        nonlocal seq
        seq += 1
        heapq.heappush(ev, (time, seq, typ, pl))

    def schedule_start(rid, when):
        r = reqs[rid]
        r["ver"] = r.get("ver", 0) + 1
        r["fire"] = when
        trees[r["tree"]]["pending"][rid] = when
        push(when, "start", (rid, r["ver"]))

    def idle_cap_check(T):
        if T["inflight"] > 0 or not T["pending"]:
            return
        earliest = min(T["pending"].values())
        if earliest > t + idle_cap:
            shift = earliest - (t + idle_cap)
            for rid in list(T["pending"]):
                schedule_start(rid, T["pending"][rid] - shift)

    def admit_or_defer(rid, when):
        r = reqs[rid]
        T = trees[r["tree"]]
        if phase == "profiling":
            schedule_start(rid, when)
            return
        if phase == "primer" and not r["primer"]:
            T["warm_wait"].append(rid)
            return
        if phase == "warmup":
            if lane_adm[r["lane"]] >= warmup_req:
                deferred.append(rid)
                return
            lane_adm[r["lane"]] += 1
            r["osl"] = 1
            schedule_start(rid, t)
            return
        schedule_start(rid, when)

    def start_tree(T):
        trees[T["root"]] = T
        T["inflight"] = 0
        T["pending"] = {}
        T["warm_wait"] = []
        T["done"] = 0
        T["prov"] = {(r["rec_t"], r["isl"]): r["id"] for r in T["requests"]}
        deps = {}
        for r in T["requests"]:
            reqs[r["id"]] = dict(
                r,
                t_start=None,
                t_first=None,
                t_end=None,
                t_admit=None,
                p_done=False,
                dependents=[],
                waiting=len(r["prereqs"]),
            )
            for q in r["prereqs"]:
                deps.setdefault(q, []).append(r["id"])
        for rid_, kids in deps.items():
            reqs[rid_]["dependents"] = kids
        for r in T["requests"]:
            if not r["prereqs"]:
                admit_or_defer(r["id"], t)
        if not T["requests"]:
            tree_finished(T)

    def new_tree_for_lane(lane, first=False):
        if first:
            tr = by_id[ids[lane % len(ids)]]
            T = make_tree(tr, lane, t_star(tr, lane))
        else:
            tid = ids[draw[0] % len(ids)]
            draw[0] += 1
            tr = by_id[tid]
            T = make_tree(tr, lane, None)
        T["trace"] = tr["id"]  # 复盘：CA_TRACE_PREFIX 用
        start_tree(T)

    def tree_finished(T):
        T["finished"] = t
        if phase == "profiling" and t > T_p + wall:
            return
        new_tree_for_lane(T["lane"])

    # ---------- serving model ----------
    def step_ms(n, mx):
        if fixed is not None:
            return fixed
        b = max(n / ranks, curve[0][0])
        if b >= curve[-1][0]:
            (x0, y0), (x1, y1) = curve[-2], curve[-1]
        else:
            (x0, y0), (x1, y1) = next(
                (p, q) for p, q in zip(curve, curve[1:]) if p[0] <= b <= q[0]
            )
        a = alpha
        if not isinstance(
            a, (int, float)
        ):  # coefficient by load: [(mean per card, ms per step per request of excess)], linear between, flat outside
            a = sorted(a)
            a = (
                a[0][1]
                if b <= a[0][0]
                else a[-1][1]
                if b >= a[-1][0]
                else next(
                    p[1] + (q[1] - p[1]) * (b - p[0]) / (q[0] - p[0])
                    for p, q in zip(a, a[1:])
                    if p[0] <= b <= q[0]
                )
            )
        return y0 + (y1 - y0) * (b - x0) / (x1 - x0) + a * max(0.0, mx - b)

    def eng_update(ei):
        """after a change of the set in decode: new token rate, next request to leave"""
        e = E[ei]
        n = sum(e["dec"])
        clog[ei].append((t, tuple(e["dec"])))
        if n == 0 or not e["heap"]:
            e["rate"] = 0.0 if n == 0 else 1000.0 / step_ms(n, max(e["dec"]))
            return
        e["rate"] = 1000.0 / step_ms(n, max(e["dec"]))
        e["ver"] += 1
        push(
            t + max(0.0, (e["heap"][0][0] - e["tau"]) / e["rate"]),
            "dfin",
            (ei, e["ver"]),
        )

    def eng_advance(ei):
        e = E[ei]
        e["tau"] += (t - e["t_last"]) * e["rate"]
        e["t_last"] = t

    def try_admit(rk):
        q = kvq[rk]
        while q:
            r = reqs[q[0]]
            need = r["isl"] + reserve
            if used[rk] + need > pool and used[rk] > 0:
                break  # a request larger than the pool goes in alone
            if EARLY_SLOT and r["osl"] > 1 and held[rk] >= cap + EARLY_SLOT_EXTRA:
                break  # 复盘：名额在留位时就占，满了就排着（P 也不开始）
            q.pop(0)
            used[rk] += need
            kvlog.append((t, rk, used[rk]))
            r["t_admit"] = t
            if EARLY_SLOT and r["osl"] > 1:
                held[rk] += 1
                r["held"] = True
            if r.pop("p_wait", None):
                p_enter(r)
            maybe_decode(r)

    def maybe_decode(r):
        if (
            not (r["p_done"] and r["t_admit"] is not None)
            or r["t_first"] is not None
            or r.get("queued")
        ):
            return
        ei, k = divmod(r["rank"], ranks)
        if r["osl"] > 1 and E[ei]["dec"][k] >= cap:
            r["queued"] = True
            runq[r["rank"]].append(r["id"])
            return  # the card already runs its maximum: wait for a slot
        join(r)

    def acc_of(r):
        u = unit(seed, "acc:" + r["id"])
        for b in ACC["bins"]:
            if b["lo"] <= r["osl"] < b["hi"]:
                return b["values"][min(len(b["values"]) - 1, int(u * len(b["values"])))]
        raise ValueError("no acceptance group for output length %d" % r["osl"])

    def join(r):
        r["t_first"] = t
        if r["osl"] <= 1:
            r["t_end"] = t
            push(t, "end", r["id"])
            return
        ei, k = divmod(r["rank"], ranks)
        e = E[ei]
        eng_advance(ei)
        if ACC:
            r["acc"] = acc_of(r)
        units = (
            (r["osl"] - 1) / r["acc"] if ACC and fixed is None else r["osl"] - 1
        )  # decode steps (curve = step time) or tokens (curve = TPOT)
        e["dec"][k] += 1
        heapq.heappush(e["heap"], (e["tau"] + units, r["id"]))
        eng_update(ei)

    def p_next(e):
        d = PE[e].start_round()
        if d is not None:
            push(t + d, "pround", e)

    def inflight_total():
        return sum(T["inflight"] for T in trees.values())

    def resume(r, e):
        """the deepest checkpoint on r's path that exists now (DYN_CKPT); r["ck"] = why the deepest static one is not there"""
        T = trees[r["tree"]]
        od = p_lru[e] if p_keep is not None else None
        why = None
        got = 0
        RANK = {
            "not run": 0,
            "late": 1,
            "other engine": 2,
            "evicted": 3,
            "kv evicted": 4,
        }  # the furthest a provider got
        cands = list(r["Kc"] or [])
        if (
            COLD_T and r.get("Kt")
        ):  # the extra end-of-prompt states of cold requests: usable only if the provider was computed whole in this run
            cands = sorted(
                [[d, pv, False] for d, pv in cands]
                + [[d, pv, True] for d, pv in r["Kt"]],
                key=lambda c: (c[0], not c[2]),
            )
        else:
            cands = [[d, pv, False] for d, pv in cands]
        if r.get("S"):
            s256_ = (min(r["S"], r["isl"] - 1) // 256) * 256
            if s256_ >= 256:
                by_d_ = {}
                for d_tc, rid_tc, nc_tc in T.get("tree_ckpts") or ():
                    if d_tc <= s256_:
                        p_tc = reqs[rid_tc]
                        if (
                            p_tc["stream"] == "main"
                            or p_tc["stream"][:2] == r["stream"][:2]
                        ) and (
                            p_tc["stream"] == r["stream"]
                            or d_tc <= p_tc.get("init_cap", d_tc)
                        ):
                            by_d_.setdefault((d_tc, nc_tc), []).append(
                                [p_tc["rec_t"], p_tc["isl"]]
                            )
                for (d_tc, nc_tc), pvs_tc in by_d_.items():
                    cands.append([d_tc, pvs_tc, nc_tc])
                if by_d_:
                    cands.sort(key=lambda c: (c[0], not c[2]))
        if (
            CACHE_RULE == "C" and r.get("Sv")
        ):  # rule C: a checkpoint at the fork point too, left by the latest request through it
            g = (min(r["S"], r["isl"] - 1) // 256) * 256
            if g > (cands[-1][0] if cands else 0):
                cands.append([g, [r["Sv"]], False])
        rd = (0, False)
        for depth, provs, need_cold in reversed(cands):
            fail = "not run"
            for pt, pisl in provs:
                p = reqs.get(T["prov"].get((pt, pisl)))
                pk = (p["tree"], p["stream"]) if p else None
                if (
                    p is not None
                    and p["stream"] != r["stream"]
                    and depth > p.get("init_cap", depth)
                ):
                    continue
                if need_cold and (
                    p is None or not p.get("whole", p["miss"] >= p["isl"])
                ):
                    continue  # that request reused a state: it left no extra one
                other = (
                    SAME_ENGINE and p is not None and p.get("engine") != e
                )  # the provider ran on another prefill engine: none of this engine's own tiers has it
                ck_host = (
                    not other
                    and (od is None or pk in od)
                    and not (FREE_DROPS_HOST and p is not None and p.get("freed"))
                )
                kv_host = not other and (KV_CAP is None or pk in kv_lru[e])
                reach = bool(L3) and (NS == 1 or not other)
                vis = (
                    p is not None
                    and p.get("t_wr") is not None
                    and t - p["t_wr"] >= (L3 or {}).get("visible_after_s", 0)
                )  # the newest pages and the checkpoint become readable X s after the write
                ck_l3 = (
                    reach
                    and L3_CK
                    and vis
                    and l3_has(e, p.get("t_ck"))
                    and (
                        not STORE_LATEST_ONLY
                        or p.get("persist")
                        or (l3last.get(pk) or [None])[-1] is p
                    )
                )  # its checkpoint was written to the store and is still there (复盘：STORE_LATEST_ONLY 时只认最新一轮)
                kv_l3 = (
                    reach and vis and l3_has(e, origin.get(pk))
                )  # the first pages under the prefix are still there
                if (
                    p is not None
                    and p.get("t_pdone") is not None
                    and p["t_pdone"] <= t
                    and "age_ck" not in r
                ):  # what the deepest finished provider left: how old it is now
                    r["age_ck"] = t - p["t_wr"] if p.get("t_wr") is not None else None
                    r["age_kv"] = t - origin[pk] if pk in origin else None
                if p is None:
                    f = "not run"  # before t* and not a warm-up primer: never sent in this run
                elif p.get("t_pdone") is None or p["t_pdone"] > t:
                    f = "late"  # sent, but its prefill has not finished
                elif other and not (ck_l3 and kv_l3):
                    f = "other engine"
                elif not (ck_host or ck_l3):
                    f = "evicted"
                elif not (kv_host or kv_l3):
                    f = "kv evicted"
                else:
                    f = None
                if f is None:
                    fail = None
                    rd = (0 if kv_host else depth, not ck_host)
                    if pk != (r["tree"], r["stream"]) and p.get("engine") == e:
                        p["forked"] = (
                            True  # another stream branches at that node on this engine: the node is a fork from now on
                        )
                    break
                if RANK[f] > RANK[fail]:
                    fail = f
            if fail is None:
                got = depth
                r["ck_from"] = pk
                r["via_t"] = need_cold
                if (
                    L3 and L3.get("refresh_on_read") and L3_R is not None
                ):  # a read from the store renews what it read (kept by time only)
                    if rd[0]:
                        origin[pk] = t
                    if rd[1]:
                        p["t_wr"] = t
                break
            if why is None:
                why = fail
        r["miss"] = r["isl"] - got + (14 if got == 0 else 36)
        r["ck"] = why if got < (r["K"] or 0) else None
        r["whole"] = got == 0
        if got and r["ck_from"] != (r["tree"], r["stream"]):
            origin[(r["tree"], r["stream"])] = origin.get(r["ck_from"], float("-inf"))
        r["l3_tokens"], r["l3_ckpt"] = rd
        return l3_read_s(rd[0] * kvb + (ckb if rd[1] else 0)) if L3 else 0.0

    def p_enter(r):
        """the request reaches its prefill engine's queue: prefix lookup, host tiers, then the queue (or the storage read first)"""
        rid = r["id"]
        e = r["engine"]
        key = (r["tree"], r["stream"])
        delay = (
            resume(r, e) if DYN_CKPT and not r["primer"] and not r.get("cold") else 0.0
        )
        if r.get("whole", r["miss"] >= r["isl"]) and r["isl"] >= 6144:
            chk_ = PE[e].chunk
            off_ = (-int(PE[e].T)) % chk_
            pos_ = off_ + ((r["isl"] - 2049 - off_) // chk_) * chk_
            r["real_tck"] = (pos_ // 256) * 256 if pos_ >= 256 else 0
        if KV_CAP is not None:
            kod = kv_lru[e]
            if key not in kod:
                kv_base[key] = (
                    (r["isl"] - r["miss"]) if r.get("ck_from") not in (None, key) else 0
                )
            fp = max(0, r["isl"] - kv_base.get(key, 0))
            kv_tot[e] += fp - kod.pop(key, 0)
            kod[key] = fp
            while kv_tot[e] > KV_CAP and len(kod) > 1:
                k_, v_ = kod.popitem(last=False)
                kv_tot[e] -= v_
        if p_keep is not None:
            od = p_lru[e]
            if key in p_seen and key not in od and not DYN_CKPT:
                r["miss"] = r["isl"]
                r["lost"] = (
                    True  # its checkpoint is gone: the whole prompt is computed again
                )
            p_seen.add(key)
            od[key] = None
            od.move_to_end(key)
            while len(od) > p_keep:
                od.popitem(last=False)
        kv_peak[e] = max(kv_peak[e], kv_tot[e])
        r["l3_wait"] = delay
        if delay > 0:
            push(
                t + delay, "padd", rid
            )  # read back from the storage tier first (host threads)
        else:
            PE[e].add(rid, r["miss"], r["osl"])
            p_next(e)

    def maybe_phase_switch():
        nonlocal phase, T_p
        if phase == "primer":
            if any(r["primer"] and r["t_end"] is None for r in reqs.values()):
                return
            phase = "warmup"
            for T in list(trees.values()):
                w = T["warm_wait"]
                T["warm_wait"] = []
                for rid in w:
                    admit_or_defer(rid, t)
        if phase == "warmup":
            lanes_done = all(
                lane_adm[l] >= warmup_req
                or not any(reqs[x]["lane"] == l for x in deferred)
                for l in range(lanes)
            )
            if (
                inflight_total() == 0
                and not any(T["pending"] for T in trees.values())
                and lanes_done
            ):
                phase = "profiling"
                T_p = t
                offs = {
                    rid: reqs[rid]["rec_t"] - trees[reqs[rid]["tree"]]["origin"]
                    for rid in deferred
                }
                T0 = min(offs.values()) if offs else 0.0
                lmin = {}  # BURST: every lane's earliest deferred request fires at the window start; the lane's other deferred requests keep their distance to it
                for rid, o in offs.items():
                    lmin[reqs[rid]["lane"]] = min(lmin.get(reqs[rid]["lane"], o), o)
                for rid, o in offs.items():
                    schedule_start(
                        rid,
                        T_p
                        + (
                            max(0.0, o - lmin[reqs[rid]["lane"]])
                            if BURST
                            else max(0.0, o - T0)
                        ),
                    )
                deferred.clear()
                for T in trees.values():
                    idle_cap_check(T)

    for lane in range(lanes):
        new_tree_for_lane(lane, first=True)
    maybe_phase_switch()
    while ev:
        t, _, typ, pl = heapq.heappop(ev)
        if T_p is not None and t > T_p + wall + grace:
            break
        if typ == "start":
            rid, ver = pl
            r = reqs[rid]
            if r.get("ver") != ver or r["t_start"] is not None:
                continue
            T = trees[r["tree"]]
            T["pending"].pop(rid, None)
            T["inflight"] += 1
            r["t_start"] = t
            for kid in r["dependents"]:
                if reqs[kid]["kind"] == "after_start":
                    admit_or_defer(kid, t + reqs[kid]["gap"])
            st = tie.randrange(NR)
            rk = min(range(NR), key=lambda i: (cnt[i], (i - st) % NR))
            cnt[rk] += 1
            r["rank"] = (
                rk  # fewest in flight; among equals the first from a random start (sgl-router policies/dp_rank.rs)
            )
            if PE:
                if CACHE_AWARE_TH is not None:  # 复盘：cache_aware
                    m = [0] * len(PE)
                    T_ = trees[r["tree"]]

                    def _eng(pv, d_cand=0):
                        q = reqs.get(T_["prov"].get(tuple(pv)))
                        if (
                            q is None
                            or q.get("t_pdone") is None
                            or q["t_pdone"] > t
                            or q.get("engine") is None
                        ):
                            return None
                        if q["stream"] != r["stream"] and d_cand > q.get(
                            "init_cap", d_cand
                        ):
                            return None
                        e_q = q["engine"]
                        if (
                            KV_CAP is not None
                            and (q["tree"], q["stream"]) not in kv_lru[e_q]
                        ):
                            return None
                        return e_q

                    for d_, pvs in list(r.get("Kc") or []) + list(r.get("Kt") or []):
                        for pv in pvs:
                            e_ = _eng(pv, d_)
                            if e_ is not None:
                                m[e_] = max(m[e_], d_)
                    if r.get("Sv") and r.get("S"):
                        q_sv = reqs.get(T_["prov"].get(tuple(r["Sv"])))
                        sv_lim = min(
                            r["S"],
                            r["isl"],
                            q_sv.get("init_cap", r["isl"])
                            if (q_sv and q_sv["stream"] != r["stream"])
                            else r["isl"],
                        )
                        e_ = _eng(r["Sv"], 0)
                        if e_ is not None:
                            m[e_] = max(m[e_], sv_lim)
                        if r["k"] == 0 and r.get("S"):
                            for _, rid_tc, _ in T_.get("tree_ckpts") or ():
                                p_tc = reqs[rid_tc]
                                e_tc = p_tc.get("engine")
                                if (
                                    e_tc is not None
                                    and (
                                        p_tc["stream"] == "main"
                                        or p_tc["stream"][:2] == r["stream"][:2]
                                    )
                                    and (
                                        KV_CAP is None
                                        or (p_tc["tree"], p_tc["stream"])
                                        in kv_lru[e_tc]
                                    )
                                ):
                                    lim_tc = min(
                                        r["S"],
                                        r["isl"],
                                        p_tc.get("init_cap", p_tc["isl"]),
                                    )
                                    if lim_tc > m[e_tc]:
                                        m[e_tc] = lim_tc
                    b_ = max(range(len(PE)), key=lambda i: (m[i], -p_inflight[i], -i))
                    if m[b_] >= CACHE_AWARE_TH:
                        e = b_
                    elif CA_TRACE_PREFIX and T_.get("trace") in trace_eng:
                        e = trace_eng[T_["trace"]]
                        r["ca_trace"] = True
                    else:
                        e = min(range(len(PE)), key=lambda i: (p_inflight[i], i))
                    if CA_TRACE_PREFIX:
                        trace_eng[T_.get("trace")] = e
                    r["ca_match"] = m[b_]
                    r["ca_by_prefix"] = m[b_] >= CACHE_AWARE_TH
                else:
                    key = (
                        ("lane", r["lane"])
                        if LANE_ROUTE
                        else (
                            (r["tree"], "main")
                            if FORK_ROUTE and r["stream"].startswith("fa")
                            else (r["tree"], r["stream"])
                        )
                    )
                    if key not in p_of:
                        p_of[key] = (
                            len(p_of) % len(PE)
                        )  # streams (or, with LANE_ROUTE, lanes) go to the engines in turn at their first request
                    e = p_of[key]
                r["engine"] = e
                p_inflight[e] += 1
                if GATE_P:
                    r["p_wait"] = (
                        True  # the prefill engine takes it up when the decode card has reserved its room (try_admit)
                    )
                else:
                    p_enter(r)
            else:
                d = p_delay(r) if p_delay else 0.0
                if d > 0:
                    push(t + d, "p_done", rid)
                else:
                    r["p_done"] = True
                    r["t_pdone"] = t
            kvq[rk].append(rid)
            try_admit(rk)
        elif typ == "padd":
            r = reqs[pl]
            PE[r["engine"]].add(pl, r["miss"], r["osl"])
            p_next(r["engine"])
        elif typ == "p_done":
            r = reqs[pl]
            r["p_done"] = True
            r["t_pdone"] = t
            maybe_decode(r)
        elif typ == "pround":
            h = PE[pl].handover() + P_EXTRA_LAT
            for rid_ in PE[pl].end_round():
                l3_write(pl, reqs[rid_])
                if h > 0:
                    push(t + h, "p_done", rid_)
                else:
                    r = reqs[rid_]
                    r["p_done"] = True
                    r["t_pdone"] = t
                    maybe_decode(r)
            p_next(pl)
        elif typ == "dfin":
            ei, ver = pl
            e = E[ei]
            if ver != e["ver"]:
                continue
            eng_advance(ei)
            freed = []
            while e["heap"] and e["heap"][0][0] <= e["tau"] + 1e-6:
                _, rid = heapq.heappop(e["heap"])
                r = reqs[rid]
                if not OVL_HOLD_STEP:
                    e["dec"][r["rank"] % ranks] -= 1
                r["t_end"] = t
                push(t, "end", rid)
                freed.append(r["rank"])
            eng_update(ei)
            if OVL_HOLD_STEP:  # 多占一步：这一行在下一步里还占着名额、也算进步长，一步之后（1 / 每秒步数）才腾出来
                for rk in freed:
                    push(t + 1.0 / e["rate"], "dfree", rk)
            else:
                for rk in freed:
                    if runq[rk] and e["dec"][rk % ranks] < cap:
                        join(reqs[runq[rk].pop(0)])
        elif typ == "dfree":
            rk = pl
            ei = rk // ranks
            e = E[ei]
            eng_advance(ei)
            e["dec"][rk % ranks] -= 1
            eng_update(ei)
            if runq[rk] and e["dec"][rk % ranks] < cap:
                join(reqs[runq[rk].pop(0)])
        elif typ == "end":
            r = reqs[pl]
            T = trees[r["tree"]]
            T["inflight"] -= 1
            T["done"] += 1
            if r.get("engine") is not None:
                p_inflight[r["engine"]] -= 1  # 复盘：路由器的在途数，到响应结束为止
            rk = r["rank"]
            cnt[rk] -= 1
            used[rk] -= r["isl"] + reserve
            kvlog.append((t, rk, used[rk]))
            if r.get("held"):
                held[rk] -= 1
            try_admit(rk)
            for kid in r["dependents"]:
                k = reqs[kid]
                if k["kind"] in ("after_end", "join"):
                    k["waiting"] -= 1
                    if k["waiting"] == 0:
                        base = (
                            reqs[k["main_prev"]]["t_end"] if k["kind"] == "join" else t
                        ) + CLIENT_LAG  # 复盘加的：客户端晚 CLIENT_LAG 秒才收到结果
                        admit_or_defer(kid, max(t + CLIENT_LAG, base + k["gap"]))
            if T["done"] >= len(T["requests"]):
                tree_finished(T)
            else:
                idle_cap_check(T)
            if phase != "profiling":
                maybe_phase_switch()
    if T_p is None:
        T_p = 0.0
    keys = (
        "id",
        "tree",
        "lane",
        "stream",
        "isl",
        "osl",
        "miss",
        "primer",
        "rank",
        "t_start",
        "t_admit",
        "t_first",
        "t_end",
        "lost",
        "S",
        "K",
        "cp",
        "ca",
        "cold",
        "ck",
        "t_pdone",
        "engine",
        "acc",
        "l3_tokens",
        "l3_ckpt",
        "l3_wait",
        "age_ck",
        "age_kv",
        "child_first",
        "via_t",
        "whole",
        "t_wr",
        "t_ck",
    )
    return dict(
        T_p=T_p,
        wall=wall,
        grace=grace,
        tail=tail,
        lanes=lanes,
        ranks=ranks,
        engines=engines,
        pool=pool,
        reserve=reserve,
        curve_end=(curve[-1][0] if curve else None),
        records=[
            {k: r.get(k) for k in keys}
            for r in reqs.values()
            if r["t_start"] is not None
        ],
        clog=clog,
        kvlog=kvlog,
        l3_first_eviction=[None if x is None else x - T_p for x in l3first],
        l3_first_own_eviction=[
            None if x is None else x - T_p for x in (l3own if L3 else [])
        ],
        host_kv_peak=kv_peak,
        host_kv_cap=KV_CAP,
        l3log=l3log,
    )


def pct(v, q):
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def summarize(res):
    """the numbers of one replay as the client would report them. Window = [T_p, T_p + wall]. A request belongs to the window when
    it STARTS in it; it is a record when it also ends within `grace` seconds after the window. rate = requests started per
    second of window (the steady request rate; the prefill table uses the same definition); the throughput divides the
    records' output tokens by window + tail, as the client does."""
    t0 = res["T_p"]
    wall = res["wall"]
    t1 = t0 + wall
    ranks = res["ranks"]
    NR = ranks * res["engines"]
    prof = [x for x in res["records"] if not x["primer"] and t0 <= x["t_start"] < t1]
    done = [
        x for x in prof if x["t_end"] is not None and x["t_end"] <= t1 + res["grace"]
    ]
    tp = sorted(
        (x["t_end"] - x["t_first"]) / (x["osl"] - 1) * 1000.0
        for x in done
        if x["osl"] > 1
    )
    tf = sorted(x["t_first"] - x["t_start"] for x in done)
    lat = [x["t_end"] - x["t_start"] for x in done]
    rate = len(prof) / wall
    dec_s = sum(x["t_end"] - x["t_first"] for x in done if x["osl"] > 1)
    dec_tok = sum(x["osl"] - 1 for x in done if x["osl"] > 1)
    wsum = sum(
        x["osl"] - 1 for x in prof
    )  # mean context of what is in decode: every request weighted by its output length (the deck's M, slide 32)
    ctx = sum((x["osl"] - 1) * (x["isl"] + (x["osl"] - 1) / 2.0) for x in prof) / max(
        1, wsum
    )
    # time averages of the decode state, exact (piecewise constant between changes)
    nsum = 0.0
    xsum = 0.0
    xw = 0.0
    nw = 0.0
    beyond = 0.0
    for log in res["clog"]:
        for (ta, c), (tb, _) in zip(log, log[1:] + [(t1, None)]):
            a, b = max(ta, t0), min(tb, t1)
            if b <= a:
                continue
            n = sum(c)
            m = n / ranks
            d = b - a
            nsum += n * d
            xsum += (max(c) - m) * d
            xw += n * (max(c) - m) * d
            nw += n * d
            if res["curve_end"] is not None and m > res["curve_end"]:
                beyond += d
    kvpeak = [0] * NR
    cur = [0] * NR
    for ta, rk, u in res["kvlog"]:
        if ta < t0:
            cur[rk] = u
            continue
        if ta > t1:
            break
        kvpeak[rk] = max(kvpeak[rk], cur[rk], u)
        cur[rk] = u
    waited = [
        (x["t_admit"] if x["t_admit"] is not None else t1 + res["grace"]) - x["t_start"]
        for x in prof
        if x["t_admit"] is None or x["t_admit"] > x["t_start"] + 1e-9
    ]
    out = dict(
        lanes=res["lanes"],
        requests_started=len(prof),
        records=len(done),
        rate=rate,
        out_tok_s=sum(x["osl"] for x in done) / (wall + res["tail"]),
        osl_mean=sum(x["osl"] for x in prof) / max(1, len(prof)),
        isl_mean=sum(x["isl"] for x in prof) / max(1, len(prof)),
        latency_mean=sum(lat) / max(1, len(lat)),
        off_time=res["lanes"] / rate - sum(lat) / max(1, len(lat))
        if rate and lat
        else float("nan"),
        uncached_mean=sum(x["miss"] for x in prof) / max(1, len(prof)),
        uncached_tok_s=sum(x["miss"] for x in prof) / wall,
        tpot_token_weighted=dec_s / max(1, dec_tok) * 1000.0,
        ttft_mean=sum(tf) / max(1, len(tf)),
        ctx_in_decode=ctx,
        decoding=nsum / wall,
        per_card=nsum / wall / NR,
        excess_time_avg=xsum / wall / res["engines"],
        excess_token_avg=xw / max(1e-9, nw),
        beyond_curve_share=beyond / wall / res["engines"],
        kv_peak=max(kvpeak) / res["pool"] if res["pool"] != float("inf") else 0.0,
        kv_wait_share=len(waited) / max(1, len(prof)),
        kv_wait_mean=sum(waited) / max(1, len(waited)),
        recomputed_share=sum(1 for x in prof if x.get("lost")) / max(1, len(prof)),
        recomputed_token_share=sum(x["miss"] for x in prof if x.get("lost"))
        / max(1, sum(x["miss"] for x in prof)),
    )
    for name, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
        out["tpot_" + name] = pct(tp, q)
        out["ttft_" + name] = pct(tf, q)
    dec = [x for x in prof if x["osl"] > 1 and x.get("acc")]
    if dec:  # per-request acceptance (ACC): request median, token average (= tokens / steps), decode steps per request
        out.update(
            acc_req_p50=pct(sorted(x["acc"] for x in dec), 0.5),
            acc_tok=sum(x["osl"] - 1 for x in dec)
            / sum((x["osl"] - 1) / x["acc"] for x in dec),
            steps_mean=sum((x["osl"] - 1) / x["acc"] for x in dec) / len(prof),
        )
    out.update(
        hit_rate=1 - sum(x["miss"] for x in prof) / max(1, sum(x["isl"] for x in prof)),
        whole_share=sum(1 for x in prof if x["miss"] >= x["isl"]) / max(1, len(prof)),
        l3_read_share=sum(1 for x in prof if x.get("l3_tokens") or x.get("l3_ckpt"))
        / max(1, len(prof)),
        l3_kv_read_share=sum(1 for x in prof if x.get("l3_tokens")) / max(1, len(prof)),
        l3_wait_mean=sum(x.get("l3_wait") or 0 for x in prof) / max(1, len(prof)),
        l3_first_eviction=res.get("l3_first_eviction"),
        host_kv_peak_share=[
            round(v / res["host_kv_cap"], 3) for v in res["host_kv_peak"]
        ]
        if res.get("host_kv_cap")
        else None,
        lost_by=dict(collections.Counter(x["ck"] for x in prof if x.get("ck"))),
        lost_tokens_mean=sum(
            x["K"] - (x["isl"] - x["miss"]) for x in prof if x.get("ck") and x.get("K")
        )
        / max(1, len(prof)),
    )
    lt = collections.Counter()
    for x in prof:
        if x.get("ck") and x.get("K"):
            lt[x["ck"]] += x["K"] - (x["isl"] - x["miss"])
    out["lost_tokens_by"] = {
        k: v / max(1, len(prof)) for k, v in lt.items()
    }  # per request of the window: tokens short of the deepest checkpoint on the path, by why
    out["cold_tokens"] = sum(x["miss"] for x in prof if x.get("cold")) / max(
        1, len(prof)
    )
    ch = [x for x in prof if x.get("child_first")]
    ages = lambda k: sorted(x[k] for x in ch if x.get(k) is not None)
    out["child_first"] = dict(
        requests=len(ch),
        share=len(ch) / max(1, len(prof)),
        other_engine=sum(1 for x in ch if x.get("ck") == "other engine")
        / max(1, len(ch)),
        age_ck_p50=pct(ages("age_ck"), 0.5),
        age_ck_p90=pct(ages("age_ck"), 0.9),
        age_kv_p50=pct(ages("age_kv"), 0.5),
        age_kv_p90=pct(ages("age_kv"), 0.9),
        with_age=len(ages("age_ck")),
    )
    return out


def contexts(res, n, seed):
    """n contexts of requests in decode at a random moment: a request is drawn in proportion to its output length (= its time in
    decode at a fixed TPOT), the moment is uniform inside its decode. For the decode single stress (stage 1 only)."""
    t0 = res["T_p"]
    t1 = t0 + res["wall"]
    prof = sorted(
        (
            x
            for x in res["records"]
            if not x["primer"] and t0 <= x["t_start"] < t1 and x["osl"] > 1
        ),
        key=lambda x: x["id"],
    )
    cum = []
    tot = 0
    for x in prof:
        tot += x["osl"] - 1
        cum.append(tot)
    out = []
    for i in range(n):
        v = unit(seed, f"ctx:{i}") * tot
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] > v:
                hi = mid
            else:
                lo = mid + 1
        x = prof[lo]
        out.append(int(x["isl"] + unit(seed, f"pos:{i}") * (x["osl"] - 1)))
    return out


if __name__ == "__main__":
    import argparse, time

    ap = argparse.ArgumentParser(
        description="one replay with an ideal prefill and a fixed TPOT (a check of the client side), summary on stdout"
    )
    ap.add_argument("dataset")
    ap.add_argument(
        "client",
        help="JSON file with the client block (or a sizing config holding one)",
    )
    ap.add_argument("--lanes", type=int, required=True)
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--tpot-ms", type=float, required=True)
    a = ap.parse_args()
    D = json.load(open(a.dataset))
    c = json.load(open(a.client))
    c = c.get("client", c)
    t = time.time()
    s = summarize(replay(D, a.lanes, dict(ranks=a.ranks, tpot_ms=a.tpot_ms), c))
    print(
        json.dumps(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}
        ),
        "| %.1f s" % (time.time() - t),
        file=sys.stdout,
    )
