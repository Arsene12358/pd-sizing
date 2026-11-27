#!/bin/bash
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: prefill single stress: one warm pass, then closed-loop levels until the token throughput stops rising.
# Replace for your environment: the clients it calls, the PD pairing, and how the engine log is read (log paths, time zone).
# Prefill single stress of the sizing method: the level runner, free of any cluster detail (no addresses, no ssh, no docker).
# Run it on a machine that reaches the engines over HTTP (Linux: GNU date). The engines must already be up: boot them your
# own way (one cluster's boot scripts are in site/). One warm pass, then one closed-loop level per entry of
# LEVELS (requests in flight per prefill engine, ascending); stops when a level adds less than TOL to the token throughput
# (saturated). Nothing else: no load on the decode engine, no control phases, at most one decode engine.
#   DATTACH=1 (default)  prefill engines in PD mode + ONE decode engine, idle: every request is paired prefill + decode
#                        (pstress_pd.py), so the KV hand-over is inside the measurement. Table: code/pdsize/ptable_psf.py.
#                        PLOGS = the prefill engines' log files, same order as the URLs, readable from here: each level's
#                        window is read out of them (pfwd.awk: forwards/s, new tokens/s, requests waiting, requests in
#                        hand-over) into engine.log. PLOG_TZ = time zone of the log timestamps (e.g. UTC).
#                        Without PLOGS there is no engine.log and ptable_psf.py cannot build the table.
#   DATTACH=0            one prefill engine alone, not in PD mode (pstress_set.py): cache emptied and prefixes re-sent
#                        before every level. Table: code/pdsize/ptable_psb.py. Reads high where the hand-over costs time.
# Output: OUTDIR/sweep.log (a RESULT line per level), OUTDIR/engine.log (DATTACH=1 with PLOGS), OUTDIR/records/.
# usage: KEY=.. DUR=60 SKIP=15 TOL=0.05 WARMC=2 [DATTACH=1] [PLOGS="a.log b.log" PLOG_TZ=UTC] \
#        plevels.sh OUTDIR SETFILE PROMPTS "LEVELS" PREFILL_URLS [BOOT_HOST BOOT_PORTS DECODE_URL RANKS]
#   PREFILL_URLS and BOOT_PORTS: comma separated, one per prefill engine (DATTACH=0: one URL).
#   Operational settings with defaults: WARM_TIMEOUT=1500 s, LEVEL_TIMEOUT=300 s per request, WARM_MISS=3 prefixes that may fail.
OUT=$1; SETF=$2; PROMPTS=$3; LEVELS=$4; PU=$5; BH=$6; BP=$7; DU=$8; N=$9
HERE=$(cd "$(dirname "$0")" && pwd); A=${DATTACH:-1}
[ -n "$KEY" ] && [ -n "$DUR" ] && [ -n "$SKIP" ] && [ -n "$TOL" ] && [ -n "$WARMC" ] && [ -s "$SETF" ] && [ -s "$PROMPTS" ] && [ -n "$LEVELS" ] && [ -n "$PU" ] || {
  echo "usage: KEY=.. DUR=.. SKIP=.. TOL=.. WARMC=.. [DATTACH=1] [PLOGS=.. PLOG_TZ=..] plevels.sh OUTDIR SETFILE PROMPTS \"LEVELS\" PREFILL_URLS [BOOT_HOST BOOT_PORTS DECODE_URL RANKS]"; exit 2; }
[ -z "${PLOGS:-}" ] || [ -n "${PLOG_TZ:-}" ] || { echo "PLOGS needs PLOG_TZ (the time zone of the engine log timestamps, e.g. UTC)"; exit 2; }
mkdir -p $OUT/records; SW=$OUT/sweep.log; EN=$OUT/engine.log
say() { echo "PLEVELS $* $(date +%T)" | tee -a $OUT/progress.log; }
val() { tail -n 1 $SW | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
keep() { grep -E "RESULT|flush_cache|Traceback|Error|rror:" >> $SW; }
if [ "$A" = 1 ]; then
  [ -n "$BH" ] && [ -n "$BP" ] && [ -n "$DU" ] && [ -n "$N" ] || { echo "DATTACH=1 needs BOOT_HOST BOOT_PORTS DECODE_URL RANKS"; exit 2; }
  C="python3 $HERE/pstress_pd.py --key $KEY --set $SETF --prompts $PROMPTS --prefill $PU --boot-host $BH --boot-port $BP --decode $DU --ranks $N --outdir $OUT/records"
  echo "CALL warm $(date '+%F %T')" >> $SW; $C --tag warm --mode warm --flush --warmc $WARMC --read-timeout ${WARM_TIMEOUT:-1500} 2>&1 | keep
  say "warm: ok $(val ok) of $(val n), $(val seconds) s, tok/s per engine $(val tok_s_per_engine), errors $(val errs)"
  [ "$(python3 -c "print(1 if int('$(val ok)') >= int('$(val n)') - ${WARM_MISS:-3} else 0)" 2>/dev/null)" = 1 ] || { say "warm pass incomplete: no levels run"; exit 1; }
fi
prev=0; k=0
for c in $LEVELS; do
  k=$((k + 1))
  if [ "$A" = 1 ]; then
    tag=p-f$c; echo "CALL $tag $(date '+%F %T')" >> $SW
    $C --tag $tag --mode loop --conc $c --duration $DUR --skip $SKIP --tail-base $((k * 1000000)) --read-timeout ${LEVEL_TIMEOUT:-300} 2>&1 | keep
    x=$(val uncached_tok_s); e=$(val n_err); w0=$(val t_w0); w1=$(val t_w1); ts=""; i=0
    for f in ${PLOGS:-}; do
      i=$((i + 1)); ta=$(TZ=$PLOG_TZ date -d @${w0%.*} +%T); tb=$(TZ=$PLOG_TZ date -d @${w1%.*} +%T)
      l=$(awk -v A=$ta -v B=$tb -v SEC=$(python3 -c "print($DUR - $SKIP)") -f $HERE/pfwd.awk $f | head -n 1)
      echo "ENGINE $tag engine$i $ta $tb | $l" >> $EN
      ts="$ts $(echo "$l" | sed -n 's/.*new tokens [0-9]* = \([0-9]*\) per s.*/\1/p')"
    done
    xe=$(python3 -c "v=[float(t) for t in '$ts'.split() if float(t) > 0]; print(sum(v) / len(v))" 2>/dev/null); [ -n "$xe" ] || xe=$x          # the engines' own count when their logs are given
  else
    tag=s-f$c; echo "CALL $tag $(date '+%F %T')" >> $SW
    python3 $HERE/pstress_set.py --url $PU --key $KEY --prompts $PROMPTS --set $SETF --mode loop --flush --warm --warmc $WARMC --conc $c --duration $DUR --skip $SKIP --tail-base $((k * 4000000)) --tag $tag --outdir $OUT/records 2>&1 | keep
    x=$(val uncached_tok_s); e=$(val n_err); xe=$x
  fi
  say "in flight $c per engine: tok/s $xe (client count $x), req/s $(val req_s), first token p50 $(val lat_p50) p90 $(val lat_p90), cached as planned $(val cached_ok_share), errors $e"
  [ "${e:-1}" = 0 ] || { say "in flight $c had errors: level not used"; continue; }
  [ "$(python3 -c "print(1 if $prev > 0 and float('${xe:-0}') < (1 + $TOL) * $prev else 0)" 2>/dev/null)" = 1 ] && { say "saturated at $c in flight (gain under $TOL)"; break; }
  prev=${xe:-0}
done
say "done: $SW"
