#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: converts the public trace dataset into conversation chains (lengths, times, shared-prefix lengths) the way the benchmark client builds them.
# Replace for your environment: all of it for another dataset or another client version.
"""traces.jsonl -> per-trace chain structure, EXACTLY as aiperf agentx-harness@56a0cf7 detect_agent_chains does
(weka_agent_chains.py): phase 1 in time order — empty-hash requests stay on chain 0; a request EXTENDS the chain whose tail
hash list is a complete prefix of its own, same model, tail ended by its start (deepest tail wins, lowest index on ties);
otherwise it FORKS a new chain whose parent is the max-LCP chain (ties: deeper tail, lower index); phase 2 — for each fork-source
request in outer order, if it is still the last hash-bearing request of its chain, elect among its forks (depth>0, no temporal
overlap, same model, not [gap>3600 s AND overlap<0.5]) the deepest (ties: earliest fork time, lowest index) and splice it on,
re-keying the other forks against the merged tail; the earliest request (after setting aside a prefix-disjoint title/preamble
request) founds the main chain. Also: per request cached_prev (blocks shared with its chain predecessor) and cached_any (longest
prefix shared with any of the last 12 requests of the trace), in tokens. usage: weka_chains2.py in.jsonl out.json [shard nshards]"""

import json, sys, heapq, math

EPS = 1e-6
SEAM_GAP = 3600.0
SEAM_OVL = 0.5
TITLE_MAX_OUT = 64


def lcp(a, b):
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def req_end(q):
    api = q.get("api_time")
    api = (
        api if isinstance(api, (int, float)) and math.isfinite(api) and api > 0 else 0.0
    )
    return float(q.get("t") or 0.0) + api


def detect(normals):
    """normals: list of (outer, req). returns (chains as lists of (outer, req), main_index)"""
    ordered = sorted(normals, key=lambda it: (float(it[1].get("t") or 0.0), it[0]))
    # preamble
    preamble = []
    if len(ordered) >= 2 and ordered[0][1].get("hash_ids"):
        o0, q0 = ordered[0]
        h0 = q0["hash_ids"]
        rest = ordered[1:]
        if not any(
            lcp(h0, o.get("hash_ids") or []) > 0 for _, o in rest if o.get("hash_ids")
        ):
            ok = True
            if (q0.get("out") or 0) > TITLE_MAX_OUT:
                blocks = set()
                for _, o in rest:
                    blocks.update(o.get("hash_ids") or [])
                ok = blocks.isdisjoint(h0)
            if ok:
                preamble = [ordered[0]]
                ordered = rest
    chains = []  # dict(reqs=[(outer,req)], tail=list, tail_outer, tail_end, tail_model, fork=None|dict(parent, fork_outer, depth, fork_time), spliced=None)
    chain_of = {}
    forks_by_tail = {}
    req_by_outer = {}

    def append(ci, outer, q):
        c = chains[ci]
        c["reqs"].append((outer, q))
        chain_of[outer] = ci
        if q.get("hash_ids"):
            c["tail"] = q["hash_ids"]
            c["tail_outer"] = outer
            c["tail_end"] = req_end(q)
            c["tail_model"] = q.get("model")

    def new_chain(fork=None):
        chains.append(
            dict(
                reqs=[],
                tail=[],
                tail_outer=None,
                tail_end=-1.0,
                tail_model=None,
                fork=fork,
                spliced=None,
            )
        )
        return len(chains) - 1

    for outer, q in ordered:
        req_by_outer[outer] = q
        h = q.get("hash_ids") or []
        if not h:
            if not chains:
                new_chain()
            chains[0]["reqs"].append((outer, q))
            chain_of[outer] = 0
            continue
        if not chains:
            append(new_chain(), outer, q)
            continue
        t = float(q.get("t") or 0.0)
        m = q.get("model")
        best, best_len = None, -1
        for idx, c in enumerate(chains):
            tl = len(c["tail"])
            if (
                tl == 0
                or tl > len(h)
                or tl <= best_len
                or c["tail_model"] != m
                or c["tail_end"] > t + EPS
                or c["tail"][tl - 1] != h[tl - 1]
            ):
                continue
            if h[:tl] == c["tail"]:
                best, best_len = idx, tl
        if best is not None:
            append(best, outer, q)
            continue
        pidx, pkey = None, (0, 0)
        for idx, c in enumerate(chains):
            if not c["tail"]:
                continue
            d = lcp(c["tail"], h)
            if d == 0:
                continue
            key = (d, len(c["tail"]))
            if key > pkey:
                pidx, pkey = idx, key
        if pidx is None and all(len(c["tail"]) == 0 for c in chains):
            append(0, outer, q)
            continue
        fork = dict(
            parent=pidx,
            fork_outer=(chains[pidx]["tail_outer"] if pidx is not None else None),
            depth=pkey[0],
            fork_time=t,
        )
        ni = new_chain(fork)
        append(ni, outer, q)
        if fork["fork_outer"] is not None and fork["depth"] > 0:
            forks_by_tail.setdefault(fork["fork_outer"], []).append(ni)
    # phase 2: seams
    alias = {}

    def resolve(i):
        while i in alias:
            i = alias[i]
        return i

    def last_hash_outer(c):
        for oi, q in reversed(c["reqs"]):
            if q.get("hash_ids"):
                return oi
        return None

    keys = sorted(forks_by_tail)
    heapq.heapify(keys)
    processed = set()
    while keys:
        fo = heapq.heappop(keys)
        if fo in processed:
            continue
        processed.add(fo)
        owner = resolve(chain_of[fo])
        oc = chains[owner]
        if last_hash_outer(oc) != fo:
            continue
        registered = [ci for ci in forks_by_tail[fo] if chains[ci]["spliced"] is None]
        tq = req_by_outer[fo]
        t_end = req_end(tq)
        tail_blocks = len(tq.get("hash_ids") or [])

        def blocked(ci):
            if tail_blocks == 0:
                return False
            gap = float(chains[ci]["reqs"][0][1].get("t") or 0.0) - t_end
            ovl = chains[ci]["fork"]["depth"] / tail_blocks
            return gap > SEAM_GAP and ovl < SEAM_OVL

        cands = [
            ci
            for ci in registered
            if chains[ci]["fork"] is not None
            and chains[ci]["fork"]["depth"] > 0
            and t_end <= float(chains[ci]["reqs"][0][1].get("t") or 0.0) + EPS
            and chains[ci]["reqs"][0][1].get("model") == tq.get("model")
            and not blocked(ci)
        ]
        if not cands:
            continue
        el = max(
            cands,
            key=lambda ci: (
                chains[ci]["fork"]["depth"],
                -chains[ci]["fork"]["fork_time"],
                -ci,
            ),
        )
        tgt = chains[el]
        oc["reqs"].extend(tgt["reqs"])
        for oi, _ in tgt["reqs"]:
            chain_of[oi] = owner
        tgt["spliced"] = owner
        alias[el] = owner
        new_tail = last_hash_outer(oc)
        if new_tail is not None:
            nth = req_by_outer[new_tail].get("hash_ids") or []
            rekeyed = False
            for ci in registered:
                c = chains[ci]
                if ci == el or c["spliced"] is not None or c["fork"] is None:
                    continue
                d = lcp(nth, c["reqs"][0][1].get("hash_ids") or [])
                if d <= 0:
                    continue
                c["fork"].update(fork_outer=new_tail, depth=d, parent=owner)
                forks_by_tail.setdefault(new_tail, []).append(ci)
                rekeyed = True
            if rekeyed and new_tail not in processed:
                heapq.heappush(keys, new_tail)
    main_index = resolve(chain_of[ordered[0][0]]) if ordered else 0
    out_chains = []
    for i, c in enumerate(chains):
        if c["spliced"] is not None:
            continue
        reqs = c["reqs"] + (preamble if i == main_index else [])
        out_chains.append(
            (
                i == main_index,
                sorted(reqs, key=lambda it: (float(it[1].get("t") or 0.0), it[0])),
            )
        )
    out_chains.sort(
        key=lambda x: (not x[0], float(x[1][0][1].get("t") or 0.0) if x[1] else 0.0)
    )
    return [r for _, r in out_chains]


src, dst = sys.argv[1], sys.argv[2]
shard, nsh = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
out = []
for li, line in enumerate(open(src)):
    if li % nsh != shard:
        continue
    r = json.loads(line)
    normals = [
        (i, q) for i, q in enumerate(r["requests"]) if q.get("type") != "subagent"
    ]
    chains = detect(normals)
    # cached tokens: chain predecessor LCP, and any-of-last-12 in trace time order
    allreqs = []  # (t, hash) in time order over main/flat and inner requests
    for c in chains:
        for outer, q in c:
            allreqs.append((float(q.get("t") or 0.0), outer, q.get("hash_ids") or []))
    for outer, q in enumerate(r["requests"]):
        if q.get("type") == "subagent":
            t0 = float(q.get("t") or 0.0)
            for x in q.get("requests") or []:
                tx = float(x.get("t") or 0.0)
                tx = tx if tx + EPS >= t0 else t0 + tx
                allreqs.append((tx, outer, x.get("hash_ids") or []))
    allreqs.sort(key=lambda z: (z[0], z[1]))
    pos = {}
    hist = [z[2] for z in allreqs]
    for k, z in enumerate(allreqs):
        pos[(z[0], z[1], id(z[2]))] = k

    def any_hit(k, h):
        m = 0
        for s in hist[max(0, k - 12) : k]:
            if s and h and s[0] == h[0]:
                m = max(m, lcp(s, h))
        return m

    idx_of = {id(z[2]): k for k, z in enumerate(allreqs)}
    chains_out = []
    for c in chains:
        prev = None
        lst = []
        for outer, q in c:
            h = q.get("hash_ids") or []
            k = idx_of[id(h)] if id(h) in idx_of else 0
            lst.append(
                dict(
                    outer=outer,
                    t=float(q.get("t") or 0.0),
                    isl=q.get("in"),
                    osl=q.get("out"),
                    api=(req_end(q) - float(q.get("t") or 0.0)),
                    model=q.get("model"),
                    type=q.get("type"),
                    cached_prev=(lcp(prev, h) if prev is not None else 0) * 64,
                    cached_any=any_hit(k, h) * 64,
                )
            )
            prev = h
        chains_out.append(lst)
    subs = []
    for outer, q in enumerate(r["requests"]):
        if q.get("type") != "subagent":
            continue
        t0 = float(q.get("t") or 0.0)
        inner = []
        prev = None
        for x in q.get("requests") or []:
            h = x.get("hash_ids") or []
            tx = float(x.get("t") or 0.0)
            tx = tx if tx + EPS >= t0 else t0 + tx
            k = idx_of.get(id(h), 0)
            inner.append(
                dict(
                    t=tx,
                    isl=x.get("in"),
                    osl=x.get("out"),
                    api=(req_end(x) - float(x.get("t") or 0.0)),
                    model=x.get("model"),
                    cached_prev=(lcp(prev, h) if prev is not None else 0) * 64,
                    cached_any=any_hit(k, h) * 64,
                )
            )
            prev = h
        subs.append(
            dict(
                outer=outer,
                t=t0,
                agent_id=q.get("agent_id"),
                duration_ms=q.get("duration_ms"),
                status=q.get("status"),
                inner=inner,
            )
        )
    out.append(dict(id=r["id"], chains=chains_out, subagents=subs))
    print(li, r["id"][:8], len(chains_out), file=sys.stderr)
json.dump(out, open(dst, "w"))
print(f"shard {shard}/{nsh}: {len(out)} traces -> {dst}", file=sys.stderr)
