#!/bin/bash
# Local, from the case directory (cases/6000d-glm53): sizing with the prefill table of the full-stack prefill stress (2026-11-27). Builds the table from
# results/RUN/sweep.log and results/RUN/engine.log (code/pdsize/ptable_psf.py), makes config copies *_fs.json (own out directories),
# then stage 1, the measured lane counts and the picks, one sizing.py at a time, 4 workers.
# usage: results/pdsize/run_fs.sh RUN "table name"
RUN=$1; NAME=$2; T=results/pdsize/ptable_pp4_fs.json
[ -s results/$RUN/sweep.log ] && [ -s results/$RUN/engine.log ] && [ -n "$NAME" ] || { echo "usage: run_fs.sh RUN \"table name\" (needs results/RUN/sweep.log and engine.log)"; exit 2; }
python3 code/pdsize/ptable_psf.py results/$RUN/sweep.log results/$RUN/engine.log $T --gpus 4 --tol 0.05 --name "$NAME" || exit 1
python3 - <<'PY'
import json, os
for b in ("dep16_dgm_10ms", "dep16_dgm_15ms", "dep16_w4a4_15ms"):
    c = json.load(open("configs/%s.json" % b)); out = "results/pdsize/%s_fs" % b
    c["out"] = "../" + out; c["prefill"]["table"] = "../results/pdsize/ptable_pp4_fs.json"
    json.dump(c, open("configs/%s_fs.json" % b, "w"), indent=1); os.makedirs(out, exist_ok=True)
PY
at() { c=$1; shift; o=results/pdsize/${c}_fs; python3 code/pdsize/sizing.py configs/${c}_fs.json at "$@" --jobs 4 > $o/at.log 2>&1; echo "== at $c $(date +%T)"; cut -c1-240 $o/at.log; }
sv() { c=$1; o=results/pdsize/${c}_fs; python3 code/pdsize/sizing.py configs/${c}_fs.json solve --jobs 4 > $o/solve.log 2>&1; echo "== solve $c $(date +%T)"; cut -c1-240 $o/solve.log; }
# the measured lane counts first, the picks after. Stage 1 (the replay with an ideal prefill engine) is computed by the first
# command of a configuration; the two 15 ms configurations have the same stage-1 inputs, so the second one takes a copy.
at dep16_dgm_15ms 1,2,516 1,2,440 1,4,1092
cp results/pdsize/dep16_dgm_15ms_fs/stage1.json results/pdsize/dep16_w4a4_15ms_fs/stage1.json
at dep16_dgm_10ms 1,2,384
at dep16_w4a4_15ms 1,4,840 1,4,920
sv dep16_dgm_10ms; sv dep16_dgm_15ms; sv dep16_w4a4_15ms
python3 - <<'PY'
import json
for b in ("dep16_dgm_10ms", "dep16_dgm_15ms", "dep16_w4a4_15ms"):
    s = json.load(open("results/pdsize/%s_fs/solve.json" % b))
    for r in s["complex"].get("rows", []): print(b, r["kp"], r["lanes"], round(r["per_gpu"], 1), round(r["tpot_p50"], 2), round(r["ttft_p50"], 2), round(r["ttft_p90"], 2), round(r["p_util"], 2))
PY
