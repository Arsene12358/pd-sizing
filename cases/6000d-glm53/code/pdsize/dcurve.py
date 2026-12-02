#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: builds the decode TPOT curve and the uneven-card coefficient from the RESULT lines of the decode single stress.
# Replace for your environment: the log line format; the curve's index (requests per card) if your decode engine is not lock-step data-parallel.
"""Decode curve file for code/pdsize/sizing.py from the decode single stress (RESULT lines of code/stress/dstress_agx.py in runs/RUN/sweep.log).
  even batches    the same number of requests on every card: per level the mean TPOT p50 of its batches -> "points"
  uneven batches  TPOT = curve(mean per card) + alpha x (busiest card - mean per card); alpha = least-squares slope through
                  the origin over the uneven batches whose mean per card lies on the curve -> "imb_alpha_ms"
A batch counts when it fitted the KV pools, had no errors and asked no card for more than --cap requests (what one card runs
at once; beyond it requests wait and the batch is not the state it was meant to be). --pool / --reserve / --gpus / --cap are
the engine's values (boot log, launch line); nothing has a default.
usage: dcurve.py OUT.json --name "DEP16 ..." --gpus 16 --pool 6799616 --reserve 16384 --cap 20 --acceptance 3.45 --even LOG [LOG ...] --uneven LOG [LOG ...]"""

import argparse, json, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--name", required=True)
ap.add_argument("--gpus", type=int, required=True)
ap.add_argument("--pool", type=int, required=True)
ap.add_argument("--reserve", type=int, required=True)
ap.add_argument("--cap", type=int, required=True)
ap.add_argument(
    "--acceptance",
    type=float,
    required=True,
    help="speculative acceptance length the stress pinned",
)
ap.add_argument("--even", nargs="+", required=True)
ap.add_argument("--uneven", nargs="+", required=True)
a = ap.parse_args()


def read(files):
    out = []
    for f in files:
        for l in open(f, errors="replace"):
            if "RESULT {" not in l:
                continue
            try:
                r = json.loads(l[l.index("{") :])
            except Exception:
                continue  # noqa: BLE001
            if r.get("mode") != "wave":
                continue
            r["why_not"] = (
                "does not fit the KV pools"
                if not r.get("fits")
                else "no TPOT"
                if not r.get("tpot_p50")
                else "%d errors" % r["n_err"]
                if r.get("n_err")
                else "a card is asked for %d, it runs %d" % (max(r["counts"]), a.cap)
                if max(r["counts"]) > a.cap
                else ""
            )
            r["file"] = f
            out.append(r)
    return out


E = [r for r in read(a.even) if len(set(r["counts"])) == 1]
U = [r for r in read(a.uneven) if len(set(r["counts"])) > 1]
for r in E + U:
    if r["why_not"]:
        print(
            "left out: %s %s (%s)"
            % (r["tag"], ",".join(map(str, r["counts"])), r["why_not"])
        )
E = [r for r in E if not r["why_not"]]
U = [r for r in U if not r["why_not"]]
ranks = E[0]["ranks"]
lv = {}
for r in E:
    lv.setdefault(r["counts"][0], []).append(r)
pts = [[b, round(st.mean(x["tpot_p50"] for x in lv[b]), 3)] for b in sorted(lv)]
print(
    "| per card | batches | TPOT p50 ms (each batch) | mean context | fewest running of the batch | most waiting |"
)
print("|---|---|---|---|---|---|")
for b, t in pts:
    print(
        "| %d | %d | %.2f (%s) | %.0fk | %s of %d | %s |"
        % (
            b,
            len(lv[b]),
            t,
            " / ".join("%.2f" % x["tpot_p50"] for x in lv[b]),
            st.mean(x["ctx_mean"] for x in lv[b]) / 1e3,
            min(x["running_min"] for x in lv[b]),
            lv[b][0]["n"],
            max(x["waiting_max"] for x in lv[b]),
        )
    )


def S(b):
    if b <= pts[0][0]:
        return pts[0][1]
    (x0, y0), (x1, y1) = next(
        ((p, q) for p, q in zip(pts, pts[1:]) if p[0] <= b <= q[0]), (pts[-2], pts[-1])
    )
    return y0 + (y1 - y0) * (b - x0) / (x1 - x0)


F = [(r, sum(r["counts"]) / ranks, max(r["counts"])) for r in U]
F = [(r, m, mx) for r, m, mx in F if pts[0][0] <= m <= pts[-1][0]]
num = sum((mx - m) * (r["tpot_p50"] - S(m)) for r, m, mx in F)
den = sum((mx - m) ** 2 for r, m, mx in F)
alpha = num / den if den else None
if alpha is None:
    raise SystemExit("no usable uneven batch: no coefficient")
print(
    "\n| requests per card | mean | busiest | TPOT p50 ms | even curve at the mean | per request of excess | curve + %.3f x excess | error |"
    % alpha
)
print("|---|---|---|---|---|---|---|---|")
for r, m, mx in F:
    p = S(m) + alpha * (mx - m)
    print(
        "| %s | %.2f | %d | %.2f | %.2f | %.3f | %.2f | %+.1f %% |"
        % (
            ",".join(map(str, r["counts"])),
            m,
            mx,
            r["tpot_p50"],
            S(m),
            (r["tpot_p50"] - S(m)) / (mx - m),
            p,
            100 * (p / r["tpot_p50"] - 1),
        )
    )
print(
    "\nimbalance coefficient %.3f ms per request by which the busiest card exceeds the mean (%d uneven batches)"
    % (alpha, len(F))
)
json.dump(
    dict(
        name=a.name,
        ranks=ranks,
        gpus=a.gpus,
        pool=a.pool,
        reserve=a.reserve,
        max_running_per_card=a.cap,
        acceptance_length=a.acceptance,
        points=pts,
        imb_alpha_ms=round(alpha, 3),
        sources=dict(even=a.even, uneven=a.uneven),
        batches={str(b): len(lv[b]) for b in sorted(lv)},
        uneven_batches=len(F),
    ),
    open(a.out, "w"),
    indent=1,
)
print("wrote", a.out)
