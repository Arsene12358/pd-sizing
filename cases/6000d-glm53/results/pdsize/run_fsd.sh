#!/bin/bash
# Local, from the case directory (cases/6000d-glm53): sizing with prefill tables measured WITH A LOADED DECODE ENGINE (site/scripts/psfd_levels.sh, 2026-11-27).
# One table per phase of the run (code/pdsize/ptable_psf.py --only pp4-dB-): the 10 ms configuration takes the table measured at
# the 10 ms level's decode load (B10 per card), the 15 ms configurations the one at the 15 ms level's (B15). Config copies
# *_fsd.json (own out directories, stage 1 copied from the *_fs runs: same key); then the measured lane counts and the picks,
# one sizing.py at a time, 4 workers.
# usage: results/pdsize/run_fsd.sh RUN B10 B15      (needs results/RUN/sweep.log and engine.log)
RUN=$1; B10=$2; B15=$3
[ -s results/$RUN/sweep.log ] && [ -s results/$RUN/engine.log ] && [ -n "$B10" ] && [ -n "$B15" ] || { echo "usage: run_fsd.sh RUN B10 B15 (needs results/RUN/sweep.log and engine.log)"; exit 2; }
for b in 0 $B10 $B15; do
  echo "== table, decode load $b per card"
  python3 code/pdsize/ptable_psf.py results/$RUN/sweep.log results/$RUN/engine.log results/pdsize/ptable_pp4_fs_d$b.json --gpus 4 --tol 0.05 --only pp4-d$b- \
    --name "PP4 in the full stack, decode engine holding $b requests per card (two PP4 on one node + DEP16 with the merged MoE kernel, e2m_go.sh flags); $RUN 2026-11-27 (request set pset_pp4_fs440.json)" || { [ $b = 0 ] || exit 1; }
done
B10=$B10 B15=$B15 python3 - <<'PY'
import json, os, shutil
for b, t in (("dep16_dgm_10ms", os.environ["B10"]), ("dep16_dgm_15ms", os.environ["B15"]), ("dep16_w4a4_15ms", os.environ["B15"])):
    c = json.load(open("configs/%s.json" % b)); out = "results/pdsize/%s_fsd" % b
    c["out"] = "../" + out; c["prefill"]["table"] = "../results/pdsize/ptable_pp4_fs_d%s.json" % t
    json.dump(c, open("configs/%s_fsd.json" % b, "w"), indent=1); os.makedirs(out, exist_ok=True)
    shutil.copy("results/pdsize/%s_fs/stage1.json" % b, out + "/stage1.json")
PY
at() { c=$1; shift; o=results/pdsize/${c}_fsd; python3 code/pdsize/sizing.py configs/${c}_fsd.json at "$@" --jobs 4 > $o/at.log 2>&1; echo "== at $c $(date +%T)"; cut -c1-240 $o/at.log; }
sv() { c=$1; o=results/pdsize/${c}_fsd; python3 code/pdsize/sizing.py configs/${c}_fsd.json solve --jobs 4 > $o/solve.log 2>&1; echo "== solve $c $(date +%T)"; cut -c1-240 $o/solve.log; }
at dep16_dgm_15ms 1,2,516 1,2,440
at dep16_dgm_10ms 1,2,384
at dep16_w4a4_15ms 1,4,840 1,4,920
sv dep16_dgm_10ms; sv dep16_dgm_15ms; sv dep16_w4a4_15ms
python3 - <<'PY'
import json
for b in ("dep16_dgm_10ms", "dep16_dgm_15ms", "dep16_w4a4_15ms"):
    s = json.load(open("results/pdsize/%s_fsd/solve.json" % b))
    for r in s["complex"].get("rows", []): print(b, r["kp"], r["lanes"], round(r["per_gpu"], 1), round(r["tpot_p50"], 2), round(r["ttft_p50"], 2), round(r["ttft_p90"], 2), round(r["p_util"], 2))
PY
