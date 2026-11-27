#!/bin/bash
# Runs ON the jump host, detached. Prefill single stress of the sizing method (2026-11-27): ONE standalone PP4 prefill
# engine on NODE (pfboot_sa2.sh; XENV / HIC pass through to it), requests from a SET drawn from the dataset replay
# (code/pdsize/pset.py). For each concurrency in LEVELS: empty the cache, send every prefix of the set once (2 in flight), then DUR s
# closed loop with that many requests in flight (first SKIP s dropped). Stops when a level adds less than TOL uncached tok/s
# over the level before (the token throughput no longer rises = saturated). A level with errors is logged and skipped.
# Result per level: one RESULT line in runs/RUN/sweep.log (requests/s, uncached tok/s, latency quantiles) -> code/pdsize/ptable_psb.py.
# usage: [XENV=..] [HIC=150] DUR=60 SKIP=15 TOL=0.05 psb_levels.sh RUN NODE SETFILE "2 4 8 16 32"
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; NODE=$2; SETF=$3; LEVELS=$4
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; IP=$NET.$NODE; D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
say() { echo "PSB $RUN $* $(date +%T)" | tee -a $L/series.log; }
val() { tail -n 1 $D/sweep.log | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
alive() { [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IP:30000/health)" = 200 ]; }
[ -n "$DUR" ] && [ -n "$SKIP" ] && [ -n "$TOL" ] && [ -s "$SETF" ] && [ -n "$LEVELS" ] || { say "DUR / SKIP / TOL / set file / levels missing: STOPPED"; exit 1; }
T=$RUN-pp4; boots=0
boot() { boots=$((boots + 1)); $S/pfboot_sa2.sh $T-$boots $NODE 4 >> $D/master.out 2>&1; grep -q "PFBOOT_SA $T-$boots .*READY" $L/series.log; }
boot || { say "engine not ready: $(grep "PFBOOT_SA $T-$boots\|BLOCKED pfboot_sa $T-$boots" $L/series.log | tail -n 1 | cut -c1-200)"; exit 1; }
say "engine up: $(grep "POOL $T-$boots" $L/series.log | tail -n 1 | cut -c1-300)"
prev=0; k=0
for c in $LEVELS; do
  alive || { boot || { say "engine not ready again"; break; }; }
  k=$((k + 1))
  $S/psb_run.sh $RUN $NODE pp4-s$c $SETF --mode loop --flush --warm --warmc 2 --conc $c --duration $DUR --skip $SKIP --tail-base $((k * 4000000)) > /dev/null
  x=$(val uncached_tok_s); e=$(val n_err)
  say "in flight $c: uncached tok/s $x, req/s $(val req_s), latency mean $(val lat_mean) p50 $(val lat_p50) p90 $(val lat_p90) p99 $(val lat_p99), cached as planned $(val cached_ok_share), engine $(val engine_uncached_tok_s), errors $e"
  if [ "${e:-1}" != 0 ]; then say "in flight $c had errors: $(tail -n 1 $D/sweep.log | grep -o '"errs".*' | cut -c1-200)"; continue; fi
  stop=$(python3 -c "print(1 if $prev > 0 and float('${x:-0}') < (1 + $TOL) * $prev else 0)" 2>/dev/null)
  [ "$stop" = 1 ] && { say "saturated at $c in flight (gain under $TOL)"; break; }
  prev=${x:-0}
done
mkdir -p $D/node$NODE; scp -q -o BatchMode=yes "root@$IP:/root/glm53-wideep/logs/$T-*.node0.args" $D/node$NODE/ 2>/dev/null
say "levels done"
