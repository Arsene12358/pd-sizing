#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: builds the prefill table (requests inside the engine -> uncached tokens/s, hand-over time) from the full-stack prefill stress.
# Replace for your environment: the parsing of the client's RESULT lines and of SGLang's "Prefill batch" log lines.
"""Prefill table from the prefill single stress IN THE FULL STACK (site/scripts/psf_levels.sh + pstress_pd.py): prefill engines with
the end-to-end launch line, decode engine attached, every request paired by the client, one output token.
Per concurrency level the runner leaves one RESULT line in sweep.log (client: requests in flight per engine, requests/s,
uncached tokens/s, first-token time = the decode engine's answer) and one ENGINE line per prefill engine in engine.log (the
engine's own "Prefill batch" lines of the same window: forwards/s, new tokens/s, requests waiting, requests whose KV is still
being handed over = "#inflight-req").
A request in flight is in one of three places: inside the prefill engine (waiting or being computed), in the hand-over, or
at the decode engine's first step. So, per engine and level:
  in hand-over        I   = mean "#inflight-req" of the engine log
  decode first step   d   = first-token time - time of the prefill engine's own answer (means; 0 if negative)
  inside the engine   n   = in flight - I - requests/s x d
  hand-over time      h   = I / requests/s + d        (Little's law; from the end of the last forward to the first token)
The token throughput of a level is the engine's own count (new tokens of its forwards inside the window, mean of the engines):
the client's count (tokens of the requests that END in the window) carries the edges of the window (2 % in the standalone
stress psb1: 28,076 by the client, 27,490 by the engine). The client's figure is printed beside it.
If the engine was idle part of the window (busy share b < 1 from its busy-time counter), the level describes the engine while
it works: n / b requests inside, tokens/s / b.
Output = the format code/pdsize/sizing.py reads: tps_sat (highest uncached tokens/s per engine; confirmed when the next level gained
less than --tol), levels = [requests inside, uncached tokens/s], handover_levels = [requests inside, seconds], points (per
level: utilisation and the first-token quantiles the client saw, hand-over included). Nothing is fitted.
usage: ptable_psf.py SWEEP.log ENGINE.log OUT.json --gpus 4 --tol 0.05 --name "PP4 ..." [--only pp4-d6-]"""

import argparse, json, re, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("engine")
ap.add_argument("out")
ap.add_argument("--gpus", type=int, required=True)
ap.add_argument("--tol", type=float, required=True)
ap.add_argument("--name", required=True)
ap.add_argument(
    "--only",
    help="use only the levels whose tag starts with this (one phase of site/scripts/psfd_levels.sh, e.g. pp4-d6-)",
)
a = ap.parse_args()
L = {}
G = {}
for l in open(a.log):
    if "RESULT {" not in l:
        continue
    j = json.loads(l[l.index("RESULT {") + 7 :])
    if a.only and not str(j.get("tag", "")).startswith(a.only):
        continue
    if j.get("mode") == "loop" and j.get("lat_q") and not j["n_err"]:
        L[j["tag"]] = j  # a repeated tag: the last run counts
PAT = re.compile(
    r"ENGINE (\S+) (\S+) \S+ \S+ \| forwards (\d+) = ([\d.]+) per s; new tokens \d+ = ([\d.]+) per s, ([\d.]+) per forward; sequences per forward ([\d.]+); queue ([\d.]+) running [\d.]+ inflight ([\d.]+)"
)
for l in open(a.engine):
    m = PAT.search(l)
    if m and int(m.group(3)) > 0:
        G.setdefault(m.group(1), {})[m.group(2)] = dict(
            fwd_s=float(m.group(4)),
            tok_s=float(m.group(5)),
            per_fwd=float(m.group(6)),
            seqs=float(m.group(7)),
            waiting=float(m.group(8)),
            handover=float(m.group(9)),
        )
stems = sorted({t.rsplit("-f", 1)[0] for t in L})
if len(stems) > 1:
    raise SystemExit(
        "the levels belong to several phases %s: one table per phase, pass --only PREFIX- (e.g. --only %s-)"
        % (stems, stems[0])
    )
rows = []
for tag, j in sorted(L.items(), key=lambda kv: kv[1]["conc"]):
    g = G.get(tag)
    if not g:
        print("level %s has no ENGINE line: left out" % tag)
        continue
    if len(g) != j["engines"]:
        print(
            "level %s: %d ENGINE lines for %d stressed engines: left out"
            % (tag, len(g), j["engines"])
        )
        continue
    I = st.mean(x["handover"] for x in g.values())
    R = j["req_s"]
    X = st.mean(x["tok_s"] for x in g.values())
    d = max(0.0, j["lat_mean"] - j["pf_lat_mean"]) if j.get("pf_lat_mean") else 0.0
    bs = [st.mean(p["engine_busy"]) for p in j["per_engine"] if p.get("engine_busy")]
    b = min(1.0, st.mean(bs)) if bs else None
    n = j["conc"] - I - R * d
    h = I / R + d
    bb = b if b else 1.0
    rows.append(
        dict(
            j=j,
            tag=tag,
            conc=j["conc"],
            R=R,
            X=X,
            I=I,
            d=d,
            n=n,
            h=h,
            busy=b,
            n_b=n / bb,
            X_b=X / bb,
            client_tok_s=j["uncached_tok_s"],
            fwd_s=st.mean(x["fwd_s"] for x in g.values()),
            per_fwd=st.mean(x["per_fwd"] for x in g.values()),
            waiting=st.mean(x["waiting"] for x in g.values()),
        )
    )
if not rows:
    raise SystemExit("no usable level in %s / %s" % (a.log, a.engine))
top = max(rows, key=lambda r: r["X"])
sat = top["X"]
after = [r for r in rows if r["conc"] > top["conc"]]
before = [r for r in rows if r["conc"] < top["conc"]]
confirmed = bool(after) or (bool(before) and sat < (1 + a.tol) * before[-1]["X"])
print(
    "in flight | req/s | uncached tok/s: engine log (used), engine counter, client (%s) | forwards/s, tokens per forward | waiting | in hand-over | busy | inside | hand-over s | first token p50 / p90"
    % top["j"].get("uncached_src")
)
for r in rows:
    j = r["j"]
    e = j.get("engine_uncached_tok_s")
    print(
        "%9d | %5.2f | %6.0f, %s, %6.0f | %.2f, %4.0f | %4.1f | %4.1f | %s | %5.1f | %.2f | %.2f / %.2f%s"
        % (
            r["conc"],
            r["R"],
            r["X"],
            ("%6.0f" % e) if e else "     -",
            r["client_tok_s"],
            r["fwd_s"],
            r["per_fwd"],
            r["waiting"],
            r["I"],
            ("%.2f" % r["busy"]) if r["busy"] else "-",
            r["n"],
            r["h"],
            j["lat_q"][500],
            j["lat_q"][900],
            "  <- saturated"
            if r is top
            else (
                "  (past saturation, not in the table)"
                if r["conc"] > top["conc"]
                else ""
            ),
        )
    )
use = [r for r in rows if r["conc"] <= top["conc"]]
bad = [r for r in use if r["n_b"] <= 0]
for r in bad:
    print(
        "level %d in flight: no request inside the engine on average (%.2f): left out of the levels"
        % (r["conc"], r["n_b"])
    )
use = sorted((r for r in use if r["n_b"] > 0), key=lambda r: r["n_b"])
levels = [[r["n_b"], r["X_b"]] for r in use]
ho = [[r["n_b"], r["h"]] for r in use]
if any(r["busy"] is None for r in use):
    print(
        "no busy-time counter in the RESULT lines: levels taken as if the engines worked the whole window"
    )
print(
    "token throughput of one engine at saturation: %.0f uncached tok/s (%s)"
    % (
        sat,
        "confirmed by the sweep's stop rule"
        if confirmed
        else "NOT confirmed: the sweep ended while the throughput was still rising, so this is a lower bound",
    )
)
print(
    "levels (requests inside -> uncached tok/s): "
    + ", ".join("%.1f -> %.0f" % (c, v) for c, v in levels)
)
print(
    "hand-over (requests inside -> s): "
    + ", ".join("%.1f -> %.2f" % (c, v) for c, v in ho)
)
pts = [
    dict(
        tag=r["tag"],
        in_flight=r["conc"],
        inside=r["n"],
        in_handover=r["I"],
        busy=r["busy"],
        util=r["X"] / sat,
        uncached_tok_s_per_engine=r["X"],
        client_uncached_tok_s_per_engine=r["client_tok_s"],
        rate_per_engine=r["R"],
        uncached_per_request=r["j"]["uncached_mean"],
        ttft_mean=r["j"]["lat_mean"],
        ttft_p50=r["j"]["lat_q"][500],
        ttft_p90=r["j"]["lat_q"][900],
        ttft_p99=r["j"]["lat_q"][990],
        records=r["j"]["n_in_window"],
        cached_ok_share=r["j"]["cached_ok_share"],
        q=r["j"]["lat_q"],
    )
    for r in rows
    if r["conc"] <= top["conc"]
]
json.dump(
    dict(
        name=a.name,
        decode_attached=True,
        gpus_per_engine=a.gpus,
        tps_sat=sat,
        saturation_confirmed=confirmed,
        set_uncached_mean=top["j"].get("set_uncached_mean"),
        levels=levels,
        handover_levels=ho,
        handover_s=st.median(h for _, h in ho),
        points=pts,
    ),
    open(a.out, "w"),
)
