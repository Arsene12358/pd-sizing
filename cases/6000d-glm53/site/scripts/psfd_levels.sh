#!/bin/bash
# Runs ON the jump host, detached. Prefill single stress in the full stack WITH A LOADED DECODE ENGINE (2026-11-27):
# psf_levels.sh (same stack, same client, same warm pass, same per-level records) run in PHASES; in each phase the decode
# engine holds a fixed number of long-running requests per card (code/stress/pdload.py, launched before the phase's levels and
# stopped after them), so the prefill levels are measured with a busy decode engine behind the prefill engines.
# PHASES = "SPEC/LEVELS;SPEC/LEVELS;..."; SPEC = 0 (decode idle) or B:TPOT_MS:CTX (B requests per card; TPOT_MS = the decode
# curve's value at B, it sizes the load's output length = seconds the phase needs / TPOT; CTX = the replay's mean context in
# decode at that level, stage1.json levels[B].ctx_in_decode); LEVELS = requests in flight per prefill engine, ascending.
# A phase's levels stop when one adds less than TOL tokens/s (engines' own count). The load counts as placed when the decode
# engine itself reports B x N running requests (/v1/loads); a phase whose load is not placed within LOADWAIT s is skipped.
# LOADC = load requests in their launch per prefill engine while the load is placed (a request leaves its launch when its
# prefill engine has answered, at the latest after LOADPACE s). After a phase the load is stopped
# and the decode engine must report 0 running requests before the next phase (else the remaining phases are not run).
# Records: runs/RUN/sweep.log (RESULT per level, tags pp4-dB-fC), engine.log (ENGINE per level and prefill engine),
# dload.log (decode running requests per rank before and after each level), out/RUN/load-dB.{log,load.json} on the prefill node.
# usage: [PXENV=..] [PXARGS=..] [HICACHE=150] [DXENV=..] [XARGS=..] [GRP=1] [FP8D=2] DUR=60 SKIP=15 TOL=0.05 WARMC=2 LOADC=8 LOADPACE=5 CTXTOL=0.05 LOADWAIT=300 \
#        psfd_levels.sh RUN N "decode nodes" PNODE SETFILE "0/12 20;6:10.18:180405/4 6 8 12 20;17:14.93:172197/4 6 8 12 20"
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; N=$2; DNODES=$3; PN=$4; SETF=$5; PHASES=$6
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; D0=$(echo $DNODES | cut -d" " -f1); IPP=$NET.$PN; IPD=$NET.$D0
say() { echo "PSFD $RUN $* $(date +%T)" | tee -a $L/series.log; }
val() { tail -n 1 $D/sweep.log | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
bye() { for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; }
drun() { curl -s -m 8 -H "Authorization: Bearer $KEY" "http://$IPD:30000/v1/loads?include=core" | python3 -c "import json,sys; v=[x['num_running_reqs'] for x in json.load(sys.stdin)['loads']]; print(sum(v), min(v), max(v), ' '.join(map(str, v)))" 2>/dev/null || echo "-1 -1 -1"; }
[ -n "$DUR" ] && [ -n "$SKIP" ] && [ -n "$TOL" ] && [ -n "$WARMC" ] && [ -n "$LOADC" ] && [ -n "$LOADPACE" ] && [ -n "$CTXTOL" ] && [ -n "$LOADWAIT" ] && [ -s "$SETF" ] && [ -n "$PHASES" ] || { say "DUR / SKIP / TOL / WARMC / LOADC / LOADPACE / CTXTOL / LOADWAIT / set file / phases missing: STOPPED"; exit 1; }
say "armed: DEP$N on [$DNODES], two PP4 on $PN, set $(basename $SETF), phases [$PHASES], prefill env [${PXENV:-}] args [${PXARGS:-}] host tier ${HICACHE:-130} GB, decode env [${DXENV:-}] args [${XARGS:-}]"
while ps -eo args | grep -q "[a]gx_master\|[a]gx_chain\|[d]sa[0-9]_master\|[d]sm_run\|[p]sb_levels\|[p]sf_levels"; do sleep 20; done
[ -f $S/skip.$RUN ] && { say "skipped (stress/skip.$RUN present): nothing started"; exit 0; }
for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; sleep 20
for n in $DNODES $PN; do
  v=$($H root@$NET.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  o=$($H root@$NET.$n "docker ps --format {{.Names}} | grep -v '^toklin-$OTHERS_OK' | tr '\n' ' '")
  [ "${v:-99999}" -le 1000 ] && [ -z "$o" ] || { say "node $n is not free (${v:-?} MiB, other containers [$o]): STOPPED, nothing started"; exit 1; }
done
case "${DXENV:-}" in *DG_SM120_MEGA_MOE_BUILD_DIR*) for n in $DNODES; do $H root@$NET.$n "rm -f /root/glm53-wideep/dgk/build_root/*/lock"; done;; esac
cd $S
(XENV="${PXENV:-}" PXTRA="--enable-hierarchical-cache --hicache-size ${HICACHE:-130} ${PXARGS:-}" $S/agx_p2.sh $RUN-p $PN 240 9000000 0.85 32 > $L/$RUN.p.out 2>&1) &
XENV="${DXENV:-}" RING=${RING:-1} GRP=${GRP:-1} FP8D=${FP8D:-1} $S/agx_d5.sh $RUN-d $N "$DNODES" ${BMAX:-20} ${MTT:-8000000} 3.45 ${RES:-16384} ${XARGS:-} > $L/$RUN.d.out 2>&1
wait
grep -q "AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: $(grep "AGXD $RUN-d \|BLOCKED agx_d $RUN-d" $L/series.log | tail -n 1 | cut -c1-240): nodes stopped, STOPPED"; bye; exit 1; }
PU="http://$IPP:30000,http://$IPP:30300"; BP=$(grep "AGXP_DONE $RUN-p bootstrap ports" $L/series.log | tail -n 1 | sed 's/.*bootstrap ports \([0-9]*\) \([0-9]*\).*/\1,\2/')
drain() {          # stop the load of $1 per card and wait until the decode engine reports no running request; 0 = drained
  $H root@$IPP "touch $OH/load-d$1.stop"; local t0=$(date +%s) got=""
  while [ $(( $(date +%s) - t0 )) -lt $LOADWAIT ]; do got=$(drun); [ "${got%% *}" -le 0 ] 2>/dev/null && break; sleep 5; done
  say "decode load $1 per card stopped: decode engine reports [sum min max: $(echo $got | cut -d' ' -f1-3)] after $(( $(date +%s) - t0 )) s; client: $($H root@$IPP "grep -h 'DONE\|Traceback\|rror' $OH/load-d$1.log | tail -n 1 | cut -c1-300")"
  [ "${got%% *}" = 0 ]
}
alive() { for u in http://$IPP:30000 http://$IPP:30300 http://$IPD:30000; do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || return 1; done; }
for i in $(seq 1 60); do alive && break; sleep 10; done
alive && [ -n "$BP" ] || { say "engines not healthy after 10 min (bootstrap ports [$BP]): nodes stopped, STOPPED"; bye; exit 1; }
say "stack up: bootstrap ports $BP; $(grep "POOL $RUN-p-a" $L/series.log | tail -n 1 | cut -c1-200); $(grep "AGXD $RUN-d " $L/series.log | tail -n 1 | cut -c1-160)"
scp -q -o BatchMode=yes $S/pstress_pd.py $S/pdload.py $S/pfwd.awk $SETF root@$IPP:$NS/ || { say "clients / pfwd.awk / set not copied: nodes stopped, STOPPED"; bye; exit 1; }
W="--key $KEY --set /work/stress/$(basename $SETF) --prompts /work/prompts_266k.npy --prefill $PU --boot-host $IPP --boot-port $BP --decode http://$IPD:30000 --ranks $N --outdir /work/out/$RUN"
C="docker exec toklin-dep python3 /work/stress/pstress_pd.py $W"; OH=/root/glm53-wideep/out/$RUN
run() { echo "CALL $1 $(date '+%F %T') | $2" >> $D/sweep.log; $H root@$IPP "$C --tag $1 $2" 2>&1 | grep -E "RESULT|flush_cache|Traceback|Error|rror:" >> $D/sweep.log; }
run warm "--mode warm --flush --warmc $WARMC --read-timeout 1500"
say "warm: ok $(val ok) of $(val n), $(val seconds) s, tok/s per engine $(val tok_s_per_engine), prefix tokens per engine $(val prefix_tokens_per_engine), errors $(val errs)"
if [ "$(python3 -c "print(1 if int('$(val ok)') >= int('$(val n)') - 3 else 0)" 2>/dev/null)" = 1 ]; then          # up to 3 prefixes may have failed
  k=0; IFS=';' read -ra PHS <<< "$PHASES"
  for ph in "${PHS[@]}"; do
    spec=${ph%%/*}; LEVELS=${ph#*/}; b=${spec%%:*}; nl=$(echo $LEVELS | wc -w)
    alive || { say "an engine is down before the phase with $b per card: STOPPED"; break; }
    if [ "$b" != 0 ]; then
      tp=$(echo $spec | cut -d: -f2); cx=$(echo $spec | cut -d: -f3); K=$((b * N))
      hold=$(python3 -c "print(int($nl * ($DUR + 25) + $LOADWAIT + 60))"); mnt=$(python3 -c "print(int(($nl * ($DUR + 25) + 90) * 1000 / $tp))")          # output long enough for the phase's levels at the curve's TPOT
      [ -n "$tp" ] && [ -n "$cx" ] && [ -n "$mnt" ] || { say "phase [$ph]: decode TPOT or context missing: phase skipped"; continue; }
      $H root@$IPP "mkdir -p $OH; rm -f $OH/load-d$b.stop; docker exec -d toklin-dep sh -c 'python3 /work/stress/pdload.py $W --per-rank $b --ctx-mean $cx --ctx-tol $CTXTOL --max-new-tokens $mnt --conc $LOADC --pace $LOADPACE --hold $hold --stop-file /work/out/$RUN/load-d$b.stop --tail-base $((900000 + b * 100000)) --tag load-d$b > /work/out/$RUN/load-d$b.log 2>&1'"
      t0=$(date +%s); got=""
      while [ $(( $(date +%s) - t0 )) -lt $LOADWAIT ]; do got=$(drun); [ "${got%% *}" -ge $K ] && break; sleep 5; done
      say "decode load $b per card ($K requests, context $cx, $mnt output tokens): decode engine reports [sum min max per rank: $got] after $(( $(date +%s) - t0 )) s; client: $($H root@$IPP "grep -h 'READY\|Traceback\|rror' $OH/load-d$b.log | tail -n 1 | cut -c1-330")"
      if [ "${got%% *}" -lt $K ]; then
        say "decode load $b per card not placed within $LOADWAIT s: phase skipped"
        drain $b || { say "decode engine not empty (or not reachable) $LOADWAIT s after the load was stopped: remaining phases not run"; break; }
        continue
      fi
    fi
    prev=0
    for c in $LEVELS; do
      alive || { say "an engine is down before $c in flight (decode load $b): STOPPED"; break; }
      k=$((k + 1)); tag=pp4-d$b-f$c; d0=$(drun)
      run $tag "--mode loop --conc $c --duration $DUR --skip $SKIP --tail-base $((k * 1000000)) --read-timeout 300"
      d1=$(drun); echo "DLOAD $tag $(date +%T) | before [$d0] | after [$d1]" >> $D/dload.log
      x=$(val uncached_tok_s); e=$(val n_err); w0=$(val t_w0); w1=$(val t_w1)
      A=$(date -u -d @${w0%.*} +%T 2>/dev/null); B=$(date -u -d @${w1%.*} +%T 2>/dev/null); eng=""; ts=""          # the engines log in UTC
      for g in a b; do
        [ -n "$A" ] && [ -n "$B" ] || break
        l=$($H root@$IPP "awk -v A=$A -v B=$B -v SEC=$(python3 -c "print($DUR - $SKIP)") -f $NS/pfwd.awk /root/glm53-wideep/logs/$RUN-p-$g.node0.log" 2>/dev/null | head -n 1)
        echo "ENGINE $tag $RUN-p-$g $A $B | $l" >> $D/engine.log
        ts="$ts $(echo "$l" | sed -n 's/.*new tokens [0-9]* = \([0-9]*\) per s.*/\1/p')"
        eng="$eng [$g: $(echo "$l" | sed 's/.*new tokens [0-9]* = \([0-9]*\) per s.*queue \([0-9.]*\) running [0-9.]* inflight \([0-9.]*\).*/\1 tok\/s, waiting \2, in hand-over \3/' | cut -c1-80)]"
      done
      xe=$(python3 -c "v=[float(t) for t in '$ts'.split() if float(t) > 0]; print(sum(v) / len(v))" 2>/dev/null); [ -n "$xe" ] || xe=$x
      say "decode load $b, in flight $c per engine: engine-log tok/s $xe, client uncached tok/s $x, req/s $(val req_s), first token mean $(val lat_mean) p50 $(val lat_p50) p90 $(val lat_p90) p99 $(val lat_p99), prefill answer mean $(val pf_lat_mean), cached as planned $(val cached_ok_share), errors $e; decode running sum min max before [$(echo $d0 | cut -d' ' -f1-3)] after [$(echo $d1 | cut -d' ' -f1-3)]; engine logs$eng"
      if [ "${e:-1}" != 0 ]; then say "decode load $b, in flight $c had errors: $(tail -n 1 $D/sweep.log | grep -o '"errs".*' | cut -c1-200)"; continue; fi
      stop=$(python3 -c "print(1 if $prev > 0 and float('${xe:-0}') < (1 + $TOL) * $prev else 0)" 2>/dev/null)
      [ "$stop" = 1 ] && { say "decode load $b: saturated at $c in flight (gain under $TOL)"; break; }
      prev=${xe:-0}
    done
    if [ "$b" != 0 ]; then
      drain $b || { say "decode engine not empty (or not reachable) $LOADWAIT s after the load was stopped: remaining phases not run"; break; }
    fi
  done
else
  say "warm pass incomplete: no levels run"
fi
mkdir -p $D/prefill$PN; scp -q -o BatchMode=yes "root@$IPP:/root/glm53-wideep/logs/$RUN-p-*.node0.*" $D/prefill$PN/ 2>/dev/null
scp -q -r -o BatchMode=yes "root@$IPP:$OH" $D/ 2>/dev/null
for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done
say "done: nodes [$DNODES $PN] stopped, results in runs/$RUN"
