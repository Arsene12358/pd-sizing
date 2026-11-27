#!/bin/bash
# Runs ON the jump host, detached. Step 3 of the sizing work (2026-11-24 night): decode single stress with AgentX-length
# contexts for ONE decode layout, on the decode configuration with the enlarged KV pool (agx_d3.sh; RING=1 = draft KV page ring).
# Stack: two PP4 PD prefill engines on PNODE (agx_p2.sh; they only compute and hand over the KV) + one DEP-N decode engine on
# DNODES. Client dstress_agx.py inside the container of PNODE: real PD requests sent to a prefill engine and to the decode
# engine with a chosen decode rank; at most 3 requests per prefill engine between "sent" and "first token".
#   warm (WARM=1)  : every prompt of the set once with 1 output token (fills the prefill caches)
#   levels         : for each b in LEVELS, WAVES waves (draws 1..WAVES) of N x b requests, the same b on every rank;
#                    output 12,000 tokens for b <= 2, else OUTLEN (9,000); stops after the level whose TPOT p50 exceeds STOP ms
#                    (default 16.5) or at the first wave that does not fit the KV pools
#   uneven waves   : UNEVEN="c0,c1,..,cN-1 c0,c1,.." = requests per rank, one wave each (same total as an even level if wanted)
# dsa4_master.sh (2026-11-25) = dsa3_master.sh booting with agx_d5.sh (FP8D=2 releases the BF16 originals of the FP8-copied projections).
# dsa3_master.sh (2026-11-25) = dsa2_master.sh booting the decode engine with agx_d4.sh: GRP=1 (sparse-attention grouping) and
# FP8D=1 (dense FP8 projection copies) are passed through the environment; XARGS as before (e.g. --init-expert-location FILE).
# usage: [PBOOT=1] [WARM=1] [RING=1] [GRP=1] [FP8D=1] [MTT=8000000] [RES=16384] [XARGS="extra decode serve args"] [UNEVEN=".."]
#        dsa2_master.sh RUN N "decode nodes" PNODE "levels"
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; N=$2; DNODES=$3; PN=$4; LEVELS=$5
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
D0=$(echo $DNODES | cut -d" " -f1); IPP=$NET.$PN; IPD=$NET.$D0; RES=${RES:-16384}
say() { echo "DSA $RUN $* $(date +%T)" | tee -a $L/series.log; }
val() { tail -n 1 $D/sweep.log | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$1'))" 2>/dev/null; }
if [ "${PBOOT:-1}" = 1 ]; then
  PXTRA="--enable-hierarchical-cache --hicache-size 130" $S/agx_p2.sh $RUN-p $PN 240 9000000 0.85 32 >> $D/master.out 2>&1
fi
BP=$(grep "AGXP_DONE .*bootstrap ports" $L/series.log | tail -n 1 | sed 's/.*bootstrap ports \([0-9]*\) \([0-9]*\).*/\1,\2/')
for u in http://$IPP:30000 http://$IPP:30300; do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || { say "prefill engine $u not healthy: STOPPED"; exit 1; }; done
RING=${RING:-1} $S/agx_d5.sh $RUN-d $N "$DNODES" 20 ${MTT:-8000000} 3.45 $RES ${XARGS:-} >> $D/master.out 2>&1
grep -q "AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: $(grep "AGXD $RUN-d \|BLOCKED agx_d $RUN-d" $L/series.log | tail -n 1 | cut -c1-300): STOPPED"; exit 1; }
POOL=$(grep "AGXD $RUN-d " $L/series.log | tail -n 1 | grep -o 'max_total_num_tokens=[0-9]*' | cut -d= -f2)
say "engines up: prefill bootstrap ports $BP, decode pool $POOL tokens per rank, $(grep "AGXD $RUN-d " $L/series.log | tail -n 1 | cut -c1-140)"
$H root@$IPD "grep -o 'DFLASH draft KV ring[^!]*\|KV Cache is allocated[^!]*\|Memory pool end. avail mem=[0-9.]* GB\|Initialized DFLASH draft runner[^!]*' /root/glm53-wideep/logs/$RUN-d.node0.log | sort | uniq -c | sort -rn | head -n 12 | cut -c1-200" > $D/boot_memory.txt 2>&1
scp -q -o BatchMode=yes $S/dstress_agx.py $S/${SET:-dset_c360_256.json} root@$IPP:/root/glm53-wideep/stress/ || { say "client not copied: STOPPED"; exit 1; }
C="docker exec toklin-dep python3 /work/stress/dstress_agx.py --key $KEY --set /work/stress/${SET:-dset_c360_256.json} --prompts /work/prompts_266k.npy --ranks $N --pool $POOL --reserve $RES --pf-conc 3 --prefill http://$IPP:30000,http://$IPP:30300 --boot-host $IPP --boot-port $BP --decode http://$IPD:30000 --outdir /work/out/$RUN"
run() { echo "CALL $1 $(date '+%F %T') | $2" >> $D/sweep.log; $H root@$IPP "$C --tag $1 $2" 2>&1 | grep -E "RESULT|Traceback|Error|rror:" >> $D/sweep.log; }
rep() { say "$1: TPOT p50 $(val tpot_p50) ms (p90 $(val tpot_p90)), tok/s per GPU $(val tok_s_per_gpu), window $(val window_s) s, context mean $(val ctx_mean), per rank $(val counts), KV fullest rank $(val kv_rank_max) mean $(val kv_rank_mean), running min $(val running_min), waiting max $(val waiting_max), fill $(val fill_s) s, cached $(val cached_share), ok $(val n_ok) errors $(val n_err)"; }
alive() { [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPD:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ]; }
if [ "${WARM:-1}" = 1 ]; then run warm "--mode warm --warmc 2"; say "warm: $(tail -n 1 $D/sweep.log | cut -c1-300)"; fi
stop=0
for b in $LEVELS; do
  O=${OUTLEN:-9000}; [ "$b" -le 2 ] && O=12000
  for w in $(seq 1 ${WAVES:-2}); do
    alive || { say "an engine is down before b=$b wave $w: STOPPED"; stop=2; break; }
    run b$b-w$w "--mode wave --b $b --draw $w --target ${TARGET:-174000} --tol 0.05 --out-len $O"
    if [ "$(val fits)" != True ]; then say "b=$b wave $w does not fit the KV pools: $(tail -n 1 $D/sweep.log | cut -c1-200)"; stop=1; break; fi
    rep "b=$b wave $w"
    t=$(val tpot_p50); [ "$(python3 -c "print(1 if float('${t:-99}') > ${STOP:-16.5} else 0)" 2>/dev/null)" = 1 ] && stop=1
  done
  [ $stop != 0 ] && break
done
k=0
for u in ${UNEVEN:-}; do
  [ $stop = 2 ] && break
  alive || { say "an engine is down before the uneven wave $u: STOPPED"; break; }
  k=$((k + 1)); run u$k "--mode wave --counts $u --draw 1 --target ${TARGET:-174000} --tol 0.05 --out-len ${OUTLEN:-9000}"
  rep "uneven $u"
done
for n in $DNODES; do mkdir -p $D/node$n; scp -q -o BatchMode=yes "root@$NET.$n:/root/glm53-wideep/logs/$RUN-d.node*.args" $D/node$n/ 2>/dev/null; done
scp -q -r -o BatchMode=yes "root@$IPP:/root/glm53-wideep/out/$RUN" $D/ 2>/dev/null
say "levels done"
