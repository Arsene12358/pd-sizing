#!/bin/bash
# Runs ON the jump host, detached. Prefill single stress of the sizing method IN THE FULL STACK (2026-11-27): the
# prefill engines exactly as in the end-to-end runs (agx_p2.sh: two PP4 on PNODE in PD prefill mode; PXENV / PXARGS / HICACHE
# as the end-to-end launcher passes them) with the decode engine attached (agx_d5.sh: DXENV / XARGS / GRP / FP8D / RING).
# No router, no official client: code/stress/pstress_pd.py pairs every request with the decode engine itself, one output token.
# Order: wait for any running chain, stop + check the nodes, boot, warm pass (every prefix of the set once, WARMC in flight
# per engine; the cache is NOT emptied afterwards: the set's prefixes exceed the GPU pool, so the host tier is in play as in
# the end-to-end runs), then for each concurrency in LEVELS a closed loop of DUR s with that many requests in flight PER ENGINE
# (first SKIP s dropped). Stops when a level adds less than TOL tokens/s (the engines' own count) over the level before
# (saturated). Every early exit after the boot stops the nodes. Then the
# logs are collected and the nodes stopped. Result per level: one RESULT line in runs/RUN/sweep.log and, per engine, one
# ENGINE line in runs/RUN/engine.log = the engine's own "Prefill batch" log lines of the same window read with pfwd.awk
# (forwards per second, new tokens per second, requests waiting, requests whose KV is still being handed over). The table
# builder needs both: requests in flight (client) - requests in hand-over (engine) = requests inside the prefill engine.
# stress/skip.RUN present = do nothing. PENG=1 stresses only the first engine (the second stays idle).
# usage: [PXENV=..] [PXARGS=..] [HICACHE=150] [DXENV=..] [XARGS=..] [GRP=1] [FP8D=2] DUR=60 SKIP=15 TOL=0.05 WARMC=8 \
#        psf_levels.sh RUN N "decode nodes" PNODE SETFILE "4 6 8 12 20 36"
# Levels: a request in flight spends about a second in the hand-over, so with few in flight almost none is inside the engine;
# take the levels a few above the inside counts wanted (inside = in flight - requests per second x hand-over time).
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; N=$2; DNODES=$3; PN=$4; SETF=$5; LEVELS=$6
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; D0=$(echo $DNODES | cut -d" " -f1); IPP=$NET.$PN; IPD=$NET.$D0
say() { echo "PSF $RUN $* $(date +%T)" | tee -a $L/series.log; }
val() { tail -n 1 $D/sweep.log | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
bye() { for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; }
[ -n "$DUR" ] && [ -n "$SKIP" ] && [ -n "$TOL" ] && [ -n "$WARMC" ] && [ -s "$SETF" ] && [ -n "$LEVELS" ] || { say "DUR / SKIP / TOL / WARMC / set file / levels missing: STOPPED"; exit 1; }
say "armed: DEP$N on [$DNODES], two PP4 on $PN, set $(basename $SETF), levels [$LEVELS], prefill env [${PXENV:-}] args [${PXARGS:-}] host tier ${HICACHE:-130} GB, decode env [${DXENV:-}] args [${XARGS:-}]"
while ps -eo args | grep -q "[a]gx_master\|[a]gx_chain\|[d]sa[0-9]_master\|[d]sm_run\|[p]sb_levels"; do sleep 20; done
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
[ "${PENG:-2}" = 1 ] && { PU="http://$IPP:30000"; BP=${BP%,*}; }
alive() { for u in http://$IPP:30000 http://$IPP:30300 http://$IPD:30000; do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || return 1; done; }
for i in $(seq 1 60); do alive && break; sleep 10; done
alive && [ -n "$BP" ] || { say "engines not healthy after 10 min (bootstrap ports [$BP]): nodes stopped, STOPPED"; bye; exit 1; }
say "stack up: bootstrap ports $BP; $(grep "POOL $RUN-p-a" $L/series.log | tail -n 1 | cut -c1-200); $(grep "AGXD $RUN-d " $L/series.log | tail -n 1 | cut -c1-160)"
scp -q -o BatchMode=yes $S/pstress_pd.py $S/pfwd.awk $SETF root@$IPP:$NS/ || { say "client / pfwd.awk / set not copied: nodes stopped, STOPPED"; bye; exit 1; }
C="docker exec toklin-dep python3 /work/stress/pstress_pd.py --key $KEY --set /work/stress/$(basename $SETF) --prompts /work/prompts_266k.npy --prefill $PU --boot-host $IPP --boot-port $BP --decode http://$IPD:30000 --ranks $N --outdir /work/out/$RUN"
run() { echo "CALL $1 $(date '+%F %T') | $2" >> $D/sweep.log; $H root@$IPP "$C --tag $1 $2" 2>&1 | grep -E "RESULT|flush_cache|Traceback|Error|rror:" >> $D/sweep.log; }
run warm "--mode warm --flush --warmc $WARMC --read-timeout 1500"
say "warm: ok $(val ok) of $(val n), $(val seconds) s, tok/s per engine $(val tok_s_per_engine), prefix tokens per engine $(val prefix_tokens_per_engine), errors $(val errs)"
if [ "$(python3 -c "print(1 if int('$(val ok)') >= int('$(val n)') - 3 else 0)" 2>/dev/null)" = 1 ]; then          # up to 3 prefixes may have failed
  prev=0; k=0
  for c in $LEVELS; do
    alive || { say "an engine is down before $c in flight: STOPPED"; break; }
    k=$((k + 1)); run pp4-f$c "--mode loop --conc $c --duration $DUR --skip $SKIP --tail-base $((k * 1000000)) --read-timeout 300"
    x=$(val uncached_tok_s); e=$(val n_err); w0=$(val t_w0); w1=$(val t_w1)
    A=$(date -u -d @${w0%.*} +%T 2>/dev/null); B=$(date -u -d @${w1%.*} +%T 2>/dev/null); eng=""; ts=""          # the engines log in UTC
    for g in a b; do
      [ -n "$A" ] && [ -n "$B" ] || break
      l=$($H root@$IPP "awk -v A=$A -v B=$B -v SEC=$(python3 -c "print($DUR - $SKIP)") -f $NS/pfwd.awk /root/glm53-wideep/logs/$RUN-p-$g.node0.log" 2>/dev/null | head -n 1)
      echo "ENGINE pp4-f$c $RUN-p-$g $A $B | $l" >> $D/engine.log
      ts="$ts $(echo "$l" | sed -n 's/.*new tokens [0-9]* = \([0-9]*\) per s.*/\1/p')"
      eng="$eng [$g: $(echo "$l" | sed 's/.*new tokens [0-9]* = \([0-9]*\) per s.*queue \([0-9.]*\) running [0-9.]* inflight \([0-9.]*\).*/\1 tok\/s, waiting \2, in hand-over \3/' | cut -c1-80)]"
    done
    xe=$(python3 -c "v=[float(t) for t in '$ts'.split() if float(t) > 0]; print(sum(v) / len(v))" 2>/dev/null); [ -n "$xe" ] || xe=$x          # the stressed engines' own token count (the client's carries the window edges)
    say "in flight $c per engine: engine-log tok/s $xe, client uncached tok/s $x ($(val uncached_src)), engine counter $(val engine_uncached_tok_s), req/s $(val req_s), first token mean $(val lat_mean) p50 $(val lat_p50) p90 $(val lat_p90) p99 $(val lat_p99), prefill answer mean $(val pf_lat_mean), cached as planned $(val cached_ok_share), errors $e; engine logs$eng"
    if [ "${e:-1}" != 0 ]; then say "in flight $c had errors: $(tail -n 1 $D/sweep.log | grep -o '"errs".*' | cut -c1-200)"; continue; fi
    stop=$(python3 -c "print(1 if $prev > 0 and float('${xe:-0}') < (1 + $TOL) * $prev else 0)" 2>/dev/null)
    [ "$stop" = 1 ] && { say "saturated at $c in flight (gain under $TOL)"; break; }
    prev=${xe:-0}
  done
else
  say "warm pass incomplete: no levels run"
fi
mkdir -p $D/prefill$PN; scp -q -o BatchMode=yes "root@$IPP:/root/glm53-wideep/logs/$RUN-p-*.node0.*" $D/prefill$PN/ 2>/dev/null
scp -q -r -o BatchMode=yes "root@$IPP:/root/glm53-wideep/out/$RUN" $D/ 2>/dev/null
for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done
say "done: nodes [$DNODES $PN] stopped, results in runs/$RUN"
