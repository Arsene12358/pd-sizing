#!/bin/bash
# Runs ON the jump host, detached (2026-11-27). Decode single stress of the sizing method for DEP16 with the merged MoE
# kernel (the configuration of f384k): adds the levels the curve of dsk16 lacks and the uneven batches. Order: wait for the
# prefill single stress (psb_levels.sh) to end, stop 82 / 83 / 86, boot the two PP4 prefill engines on 86 WITHOUT the kernel
# variables (they only compute the KV and hand it over; with the variables their expert weights would be converted for the
# decode kernel), then dsa5_master.sh (= dsa4_master.sh with the context set named by SET) with PBOOT=0 and the warm pass, then
# stop the three nodes. Contexts: SET, drawn in stage 1 of the sizing (code/pdsize/dset.py); every batch's mean within 5 % of TARGET.
# usage: dsm_run.sh RUN "levels" TARGET "uneven batches"
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; LEVELS=$2; TARGET=$3; UNEVEN=$4
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
say() { echo "DSM $RUN $* $(date +%T)" >> $L/series.log; }
say "armed: waits for psb_levels.sh; levels [$LEVELS], target $TARGET, uneven [$UNEVEN]"
while ps -eo args | grep -q "[p]sb_levels.sh\|[a]gx_master\|[a]gx_chain\|[d]sa4_master\|[d]gm_check"; do sleep 20; done
for n in 82 83 86; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; sleep 20
for n in 82 83 86; do
  v=$($H root@$NET.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  o=$($H root@$NET.$n "docker ps --format {{.Names}} | grep -v '^toklin-$OTHERS_OK' | tr '\n' ' '")
  [ "${v:-99999}" -le 1000 ] && [ -z "$o" ] || { say "node $n is not free (${v:-?} MiB, other containers [$o]): STOPPED, nothing started"; exit 1; }
done
for n in 82 83; do $H root@$NET.$n "rm -f /root/glm53-wideep/dgk/build_root/*/lock"; done
cd $S
PXTRA="--enable-hierarchical-cache --hicache-size 130" ./agx_p2.sh $RUN-p 86 240 9000000 0.85 32 > $L/$RUN.p.out 2>&1
for u in http://$NET.86:30000 http://$NET.86:30300; do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || { say "prefill engine $u not healthy: STOPPED"; exit 1; }; done
say "prefill engines up (no kernel variables): $(grep "AGXP_DONE $RUN-p" $L/series.log | tail -n 1 | cut -c1-120)"
env XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root" PBOOT=0 WARM=1 RING=1 GRP=1 FP8D=2 XARGS="--init-expert-location /work/placement/ep16_deepseek_agentx.pt" SET=dset_dep16_288.json TARGET=$TARGET UNEVEN="$UNEVEN" ./dsa5_master.sh $RUN 16 "82 83" 86 "$LEVELS" > $L/$RUN.out 2>&1
for n in 82 83 86; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done
say "done: nodes 82 83 86 stopped, results in runs/$RUN"
