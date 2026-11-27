#!/bin/bash
# Runs ON the jump host, detached. This site's driver for the level runners without cluster details (code/stress/plevels.sh,
# code/stress/dlevels.sh): boots the stack of the end-to-end runs (two PP4 on PNODE + one DEP-N on the decode nodes; flags from the
# environment exactly as psf_levels.sh takes them), copies those files from $S/gen to the prefill node, runs the runners
# inside the container there (they only get engine addresses and the prefill engines' log files), collects, stops the nodes.
# PARTS = "p", "d" or "p d". Everything a runner needs is passed on its own command line: see the two calls below.
# usage: [PXENV=..] [PXARGS=..] [HICACHE=150] [DXENV=..] [XARGS=..] [GRP=1] [FP8D=2] PARTS="p d" \
#        PSET=pset.json PLEVELS="4 6 8 12 20 36" DSET=dset.json DLEVELS="17 18" DTARGET=171788 DUNEVEN="c0,.. c0,.." DOUTLEN=9000 DSTOP=16.5 \
#        gval.sh RUN N "decode nodes" PNODE
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; N=$2; DNODES=$3; PN=$4
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; D=/root/toklin-glm53/runs/$RUN; mkdir -p $D
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; D0=$(echo $DNODES | cut -d" " -f1); IPP=$NET.$PN; IPD=$NET.$D0; G=$S/gen
say() { echo "GVAL $RUN $* $(date +%T)" | tee -a $L/series.log; }
bye() { for n in $DNODES $PN; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; }
[ -n "$PARTS" ] && [ -n "$RUN" ] && [ -n "$PN" ] || { say "PARTS / RUN / nodes missing: STOPPED"; exit 1; }
say "armed: DEP$N on [$DNODES], two PP4 on $PN, parts [$PARTS]"
while ps -eo args | grep -q "[a]gx_master\|[a]gx_chain\|[d]sa[0-9]_master\|[d]sm_run\|[p]sb_levels\|[p]sf_levels\|[p]sfd_levels"; do sleep 20; done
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
grep -q "AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: nodes stopped, STOPPED"; bye; exit 1; }
PU="http://$IPP:30000,http://$IPP:30300"; BP=$(grep "AGXP_DONE $RUN-p bootstrap ports" $L/series.log | tail -n 1 | sed 's/.*bootstrap ports \([0-9]*\) \([0-9]*\).*/\1,\2/')
POOL=$(grep "AGXD $RUN-d " $L/series.log | tail -n 1 | grep -o 'max_total_num_tokens=[0-9]*' | cut -d= -f2)
alive() { for u in http://$IPP:30000 http://$IPP:30300 http://$IPD:30000; do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || return 1; done; }
for i in $(seq 1 60); do alive && break; sleep 10; done
alive && [ -n "$BP" ] && [ -n "$POOL" ] || { say "engines not healthy after 10 min (bootstrap ports [$BP], decode pool [$POOL]): nodes stopped, STOPPED"; bye; exit 1; }
say "stack up: bootstrap ports $BP, decode pool $POOL tokens per rank"
$H root@$IPP "mkdir -p $NS/gen /root/glm53-wideep/out/$RUN"
scp -q -o BatchMode=yes $G/plevels.sh $G/dlevels.sh $G/pstress_pd.py $G/dstress_agx.py $G/pfwd.awk ${PSET:-} ${DSET:-} root@$IPP:$NS/gen/ || { say "generic files not copied: nodes stopped, STOPPED"; bye; exit 1; }
W=/work/stress/gen; O=/work/out/$RUN
for part in $PARTS; do
  alive || { say "an engine is down before part $part: STOPPED"; break; }
  if [ "$part" = p ]; then
    say "prefill runner starts: set $(basename $PSET), levels [$PLEVELS]"
    $H root@$IPP "docker exec -e KEY=$KEY -e DUR=60 -e SKIP=15 -e TOL=0.05 -e WARMC=2 -e PLOGS='/work/logs/$RUN-p-a.node0.log /work/logs/$RUN-p-b.node0.log' -e PLOG_TZ=UTC toklin-dep bash $W/plevels.sh $O/p $W/$(basename $PSET) /work/prompts_266k.npy '$PLEVELS' $PU $IPP $BP http://$IPD:30000 $N" > $L/$RUN.plevels.out 2>&1
    grep "PLEVELS" $L/$RUN.plevels.out | cut -c1-330 | while read l; do echo "GVAL $RUN $l" >> $L/series.log; done
  elif [ "$part" = d ]; then
    say "decode runner starts: set $(basename $DSET), levels [$DLEVELS], target $DTARGET, uneven [$DUNEVEN]"
    $H root@$IPP "docker exec -e KEY=$KEY -e WAVES=2 -e TARGET=$DTARGET -e CTXTOL=0.05 -e OUTLEN=$DOUTLEN -e STOP_MS=$DSTOP -e PFCONC=3 -e WARMC=2 -e UNEVEN='$DUNEVEN' toklin-dep bash $W/dlevels.sh $O/d $W/$(basename $DSET) /work/prompts_266k.npy '$DLEVELS' $PU $IPP $BP http://$IPD:30000 $N $POOL ${RES:-16384}" > $L/$RUN.dlevels.out 2>&1
    grep "DLEVELS" $L/$RUN.dlevels.out | cut -c1-330 | while read l; do echo "GVAL $RUN $l" >> $L/series.log; done
  fi
done
scp -q -r -o BatchMode=yes "root@$IPP:/root/glm53-wideep/out/$RUN" $D/ 2>/dev/null
mkdir -p $D/prefill$PN; scp -q -o BatchMode=yes "root@$IPP:/root/glm53-wideep/logs/$RUN-p-*.node0.*" $D/prefill$PN/ 2>/dev/null
bye
say "done: nodes [$DNODES $PN] stopped, results in runs/$RUN"
echo "GVAL_GO $RUN ended $(date +%T)" >> $L/series.log
