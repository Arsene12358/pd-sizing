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
    p_of = {}
    p_seen = set()
    p_lru = [collections.OrderedDict() for _ in PE]
    p_keep = (pe["state_slots"] // 2) if pe and pe.get("state_slots") else None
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
            cached = (
                0
                if primer
                else min(q["isl"], max(q.get("cached_prev", 0), q.get("cached_any", 0)))
            )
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
            seq_ = []
            if k0 >= 1 and (sname == "main" or child_mode[sname][0] == "live"):
                seq_.append(rec(rs[k0 - 1], sname, k0 - 1, primer=True))
            for k in range(k0, len(rs)):
                r = rec(rs[k], sname, k)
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
            T = make_tree(by_id[tid], lane, None)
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
        return y0 + (y1 - y0) * (b - x0) / (x1 - x0) + alpha * max(0.0, mx - b)

    def eng_update(ei):
        """after a change of the set in decode: new token rate, next request to leave"""
        e = E[ei]
        n = sum(e["dec"])
        clog[ei].append((t, tuple(e["dec"])))
        if n == 0:
            e["rate"] = 0.0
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
            q.pop(0)
            used[rk] += need
            kvlog.append((t, rk, used[rk]))
            r["t_admit"] = t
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

    def join(r):
        r["t_first"] = t
        if r["osl"] <= 1:
            r["t_end"] = t
            push(t, "end", r["id"])
            return
        ei, k = divmod(r["rank"], ranks)
        e = E[ei]
        eng_advance(ei)
        e["dec"][k] += 1
        heapq.heappush(e["heap"], (e["tau"] + r["osl"] - 1, r["id"]))
        eng_update(ei)

    def p_next(e):
        d = PE[e].start_round()
        if d is not None:
            push(t + d, "pround", e)

    def inflight_total():
        return sum(T["inflight"] for T in trees.values())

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
                for rid, o in offs.items():
                    schedule_start(rid, T_p + max(0.0, o - T0))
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
                key = (r["tree"], r["stream"])
                if key not in p_of:
                    p_of[key] = len(p_of) % len(
                        PE
                    )  # streams go to the engines in turn at their first request
                e = p_of[key]
                if p_keep is not None:
                    od = p_lru[e]
                    if key in p_seen and key not in od:
                        r["miss"] = r["isl"]
                        r["lost"] = (
                            True  # its checkpoint is gone: the whole prompt is computed again
                        )
                    p_seen.add(key)
                    od[key] = None
                    od.move_to_end(key)
                    while len(od) > p_keep:
                        od.popitem(last=False)
                PE[e].add(rid, r["miss"], r["osl"])
                p_next(e)
            else:
                d = p_delay(r) if p_delay else 0.0
                if d > 0:
                    push(t + d, "p_done", rid)
                else:
                    r["p_done"] = True
            kvq[rk].append(rid)
            try_admit(rk)
        elif typ == "p_done":
            r = reqs[pl]
            r["p_done"] = True
            maybe_decode(r)
        elif typ == "pround":
            h = PE[pl].handover()
            for rid_ in PE[pl].end_round():
                if h > 0:
                    push(t + h, "p_done", rid_)
                else:
                    r = reqs[rid_]
                    r["p_done"] = True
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
                e["dec"][r["rank"] % ranks] -= 1
                r["t_end"] = t
                push(t, "end", rid)
                freed.append(r["rank"])
            eng_update(ei)
            for rk in freed:
                if runq[rk] and e["dec"][rk % ranks] < cap:
                    join(reqs[runq[rk].pop(0)])
        elif typ == "end":
            r = reqs[pl]
            T = trees[r["tree"]]
            T["inflight"] -= 1
            T["done"] += 1
            rk = r["rank"]
            cnt[rk] -= 1
            used[rk] -= r["isl"] + reserve
            kvlog.append((t, rk, used[rk]))
            try_admit(rk)
            for kid in r["dependents"]:
                k = reqs[kid]
                if k["kind"] in ("after_end", "join"):
                    k["waiting"] -= 1
                    if k["waiting"] == 0:
                        base = (
                            reqs[k["main_prev"]]["t_end"] if k["kind"] == "join" else t
                        )
                        admit_or_defer(kid, max(t, base + k["gap"]))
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
