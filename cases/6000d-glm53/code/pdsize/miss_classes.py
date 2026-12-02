#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: splits the uncached prompt tokens of one end-to-end point into request classes, replay and run side by side.
# Replace for your environment: the per-request export of your client (columns below) and the replay it is compared with.
"""Where the prefill work of one end-to-end point comes from, by request class, for the replay and for the run (2026-11-27).
Classes (a request is a continuation when an earlier request has the same stream: (tree, stream) in the replay, conversation id in the run;
primers / warm-up requests count as predecessors, only requests started in the profiling window are counted):
  first          first request of a stream
  hit            continuation that came back with cached tokens > 0 (replay: miss < prompt): its uncached tokens
  zero_near      continuation with cached = 0 and fewer than CUT other requests started between its predecessor's start and its own
  zero_far       the same with at least CUT other requests in between (replay: also split into "lost" = the checkpoint rule fired)
and the share of continuations with cached = 0 by the number of other requests started in between.
usage (from the case directory): python3 code/pdsize/miss_classes.py CONFIG KP LANES TAG [--cut=2000] [--json=OUT.json]
  CONFIG = configuration of the point (configs/...), KP = prefill engines, LANES, TAG = results/e2e/TAG.compact.json.gz
  TAG.compact.json.gz = one row per request of the client's export:
  [conversation id, turn, agent depth, phase (w = warm-up, p = profiling), start s, latency s, first token s, prompt tokens, cached tokens, output tokens]
One replay in this process (a few seconds); do not start it while another pdsize job runs."""

import bisect, collections, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
import sizing as SZ  # noqa: E402

EDGES = [0, 300, 600, 1200, 2000, 2500, 3200, 4000, 5000, 6000, 8000, 12000, 10**9]
args = [x for x in sys.argv[1:] if not x.startswith("--")]
opt = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--"))
cfg, kp, lanes, tag = args[0], int(args[1]), int(args[2]), args[3]
CUT = int(opt.get("cut", 2000))


def classes(rows):
    """rows: per stream the time-ordered requests (start, prompt, cached, counted, lost); returns the class table and the zero share by requests in between"""
    starts = sorted(r[0] for rs in rows.values() for r in rs)
    n = 0
    C = collections.Counter()
    T = collections.Counter()
    H = [[0, 0, 0] for _ in EDGES[1:]]
    for rs in rows.values():
        for j, b in enumerate(rs):
            if not b[3]:
                continue
            n += 1
            miss = b[1] - b[2]
            if j == 0:
                c = "first"
            else:
                others = bisect.bisect_left(starts, b[0]) - bisect.bisect_right(
                    starts, rs[j - 1][0]
                )
                zero = b[2] == 0
                c = ("zero_far" if others >= CUT else "zero_near") if zero else "hit"
                k = bisect.bisect_right(EDGES, others) - 1
                H[k][0] += 1
                H[k][1] += zero
                H[k][2] += b[1] if zero else 0
                if b[4]:
                    C["lost"] += 1
                    T["lost"] += miss
            C[c] += 1
            T[c] += miss
    tot = sum(T[c] for c in ("first", "hit", "zero_near", "zero_far"))
    return dict(
        requests=n,
        streams=len(rows),
        uncached_per_request=tot / n,
        classes={
            c: dict(
                requests=C[c],
                tokens=T[c],
                per_request=T[c] / n,
                mean=(T[c] / C[c] if C[c] else 0),
            )
            for c in ("hit", "first", "zero_near", "zero_far", "lost")
        },
        zero_share=[
            dict(
                lo=lo,
                hi=(hi if hi < 10**9 else None),
                continuations=h[0],
                zero=h[1],
                zero_tokens=h[2],
            )
            for (lo, hi), h in zip(zip(EDGES, EDGES[1:]), H)
            if h[0]
        ],
    )


SZ._init(cfg)
s, res = SZ.run((lanes, "real", kp), keep=True)
t0 = res["T_p"]
t1 = t0 + res["wall"]
M = collections.defaultdict(list)
for x in sorted(res["records"], key=lambda x: x["t_start"]):
    M[(x["tree"], x["stream"])].append(
        (
            x["t_start"],
            x["isl"],
            x["isl"] - x["miss"],
            (not x["primer"]) and t0 <= x["t_start"] < t1,
            bool(x.get("lost")),
        )
    )
A = json.load(gzip.open(os.path.join(S, "results", "e2e", tag + ".compact.json.gz")))
A.sort(key=lambda r: r[4])
R = collections.defaultdict(list)
for r in A:
    R[r[0]].append((r[4], r[7], r[8], r[3] == "p", False))
out = dict(
    what="prefill work by request class, replay against the run",
    config=cfg,
    kp=kp,
    lanes=lanes,
    tag=tag,
    cut=CUT,
    code=dict(
        sizing=SZ.md5(os.path.join(HERE, "sizing.py")),
        replay=SZ.md5(os.path.join(HERE, "replay_agentx.py")),
    ),
    replay=classes(M),
    measured=classes(R),
)
NAME = dict(
    hit="continuation with a cache hit",
    first="first request of a stream",
    zero_near="continuation, cached 0, < %d requests in between" % CUT,
    zero_far="continuation, cached 0, >= %d requests in between" % CUT,
    lost="  of the replay's cached-0 continuations: checkpoint rule fired",
)
for side in ("replay", "measured"):
    d = out[side]
    print(
        "%s: %d requests, %d streams, uncached %.0f per request"
        % (side.upper(), d["requests"], d["streams"], d["uncached_per_request"])
    )
    for c in ("hit", "first", "zero_near", "zero_far", "lost"):
        v = d["classes"][c]
        if v["requests"]:
            print(
                "  %-58s n %6d  %6.1f M tokens  %5.0f per request  mean %6.0f"
                % (
                    NAME[c],
                    v["requests"],
                    v["tokens"] / 1e6,
                    v["per_request"],
                    v["mean"],
                )
            )
    print(
        "  share of continuations with cached 0 by other requests started in between: "
        + ", ".join(
            "%s-%s %.1f %% (%d)"
            % (
                z["lo"],
                z["hi"] or "",
                100.0 * z["zero"] / z["continuations"],
                z["continuations"],
            )
            for z in d["zero_share"]
        )
    )
if opt.get("json"):
    json.dump(out, open(opt["json"], "w"), indent=1)
    print("wrote", opt["json"])
