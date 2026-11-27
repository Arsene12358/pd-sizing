#!/bin/bash
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: decode single stress: waves with the same number of requests on every decode rank, up to the TPOT target. NOT yet run on a cluster in this form.
# Replace for your environment: the client it calls and the rank-wise placement.
# Decode single stress of the sizing method: the level runner, free of any cluster detail (no addresses, no ssh, no docker).
# Run it on a machine that reaches the engines over HTTP. The engines must already be up: prefill engine(s) in PD mode
# (they only compute the KV and hand it over) + the decode engine under test (boot scripts of one cluster: site/).
# Warm pass (every prompt of the context set once), then for each b in LEVELS: WAVES waves of RANKS x b requests, b on every
# decode rank, each wave's mean context within CTXTOL of TARGET, timed only while all its requests decode (dstress_agx.py).
# Stops after the level whose TPOT p50 exceeds STOP_MS, or at the first wave that does not fit the KV pools. Then the
# uneven waves: UNEVEN="c0,c1,..,cN-1 c0,c1,.." = requests per rank, one wave each.
# From the sizing: SETFILE and the uneven batches = code/pdsize/dset.py; TARGET = stage 1's mean context in decode.
#   OUTLEN       output tokens per request: enough for the wave to decode together for a while
#   OUTLEN_SMALL / SMALL_UPTO (optional)  levels up to SMALL_UPTO use OUTLEN_SMALL (few requests decode faster)
#   STOP_MS      stop after the level whose TPOT p50 exceeds it: a little above the largest TPOT target
#   PFCONC       requests per prefill engine between "sent" and "first token" (limit of the prefill engine's cache loader)
# Output: OUTDIR/sweep.log (a RESULT line per wave) -> code/pdsize/dcurve.py; OUTDIR/records/.
# usage: KEY=.. WAVES=2 TARGET=.. CTXTOL=0.05 OUTLEN=.. STOP_MS=.. PFCONC=.. WARMC=2 [OUTLEN_SMALL=.. SMALL_UPTO=..] [UNEVEN=".."] \
#        dlevels.sh OUTDIR SETFILE PROMPTS "LEVELS" PREFILL_URLS BOOT_HOST BOOT_PORTS DECODE_URL RANKS POOL RESERVE
#   POOL = KV pool of one decode rank in tokens (boot log), RESERVE = reserved decode tokens per request (launch line).
OUT=$1; SETF=$2; PROMPTS=$3; LEVELS=$4; PU=$5; BH=$6; BP=$7; DU=$8; N=$9; POOL=${10}; RES=${11}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -n "$KEY" ] && [ -n "$WAVES" ] && [ -n "$TARGET" ] && [ -n "$CTXTOL" ] && [ -n "$OUTLEN" ] && [ -n "$STOP_MS" ] && [ -n "$PFCONC" ] && [ -n "$WARMC" ] && [ -s "$SETF" ] && [ -s "$PROMPTS" ] && [ -n "$RES" ] || {
  echo "usage: KEY=.. WAVES=.. TARGET=.. CTXTOL=.. OUTLEN=.. STOP_MS=.. PFCONC=.. WARMC=.. [OUTLEN_SMALL=.. SMALL_UPTO=..] [UNEVEN=..] dlevels.sh OUTDIR SETFILE PROMPTS \"LEVELS\" PREFILL_URLS BOOT_HOST BOOT_PORTS DECODE_URL RANKS POOL RESERVE"; exit 2; }
mkdir -p $OUT/records; SW=$OUT/sweep.log
say() { echo "DLEVELS $* $(date +%T)" | tee -a $OUT/progress.log; }
val() { tail -n 1 $SW | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
C="python3 $HERE/dstress_agx.py --key $KEY --set $SETF --prompts $PROMPTS --ranks $N --pool $POOL --reserve $RES --pf-conc $PFCONC --prefill $PU --boot-host $BH --boot-port $BP --decode $DU --outdir $OUT/records"
run() { echo "CALL $1 $(date '+%F %T') | $2" >> $SW; $C --tag $1 $2 2>&1 | grep -E "RESULT|Traceback|Error|rror:" >> $SW; }
rep() { say "$1: TPOT p50 $(val tpot_p50) ms (p90 $(val tpot_p90)), tok/s per GPU $(val tok_s_per_gpu), window $(val window_s) s, context mean $(val ctx_mean), per rank $(val counts)"; }
run warm "--mode warm --warmc $WARMC"; say "warm: $(tail -n 1 $SW | cut -c1-200)"
stop=0
for b in $LEVELS; do
  O=$OUTLEN; [ -n "${SMALL_UPTO:-}" ] && [ "$b" -le "$SMALL_UPTO" ] && O=${OUTLEN_SMALL:?OUTLEN_SMALL is needed with SMALL_UPTO}
  for w in $(seq 1 $WAVES); do
    run b$b-w$w "--mode wave --b $b --draw $w --target $TARGET --tol $CTXTOL --out-len $O"
    if [ "$(val fits)" != True ]; then say "b=$b wave $w does not fit the KV pools (or failed): $(tail -n 1 $SW | cut -c1-200)"; stop=1; break; fi
    rep "b=$b wave $w"
    t=$(val tpot_p50); [ "$(python3 -c "print(1 if float('${t:-1e9}') > $STOP_MS else 0)" 2>/dev/null)" = 1 ] && stop=1
  done
  [ $stop != 0 ] && break
done
k=0
for u in ${UNEVEN:-}; do
  k=$((k + 1)); run u$k "--mode wave --counts $u --draw 1 --target $TARGET --tol $CTXTOL --out-len $OUTLEN"
  rep "uneven $u"
done
say "done: $SW"
