#!/bin/bash
# Runs ON the jump host, detached. End-to-end run of the 15 ms tier with the DeepGEMM-based mega kernel on 24 GPUs
# (2026-11-27): DEP16 on 82 + 83 (kernel over lsa_where_reachable, AgentX placement table) + two PP4 on 86, every other
# setting as e2k16 (point f384k): host-only checkpoints, shortest-prefill-first aging 0.05, host tier 150 GB, grouping,
# dense FP8 released, router least_in_flight, aiperf 0.13.0. agx_master10.sh checks that the nodes are free, boots, runs the
# points, stops the stack and collects the logs.
# usage: e2m_go.sh RUN "TAG:LANES:SECONDS ..."
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
RUN=$1; PTS=$2
[ -n "$RUN" ] && [ -n "$PTS" ] || { echo "usage: e2m_go.sh RUN \"TAG:LANES:SECONDS ...\""; exit 2; }
for n in 82 83; do $H root@$NET.$n "rm -f /root/glm53-wideep/dgk/build_root/*/lock"; done
cd $S
DTAG=agxd9-$RUN PNODES="86" PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" HICACHE=150 GRP=1 FP8D=2 DXENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root" XARGS="--init-expert-location /work/placement/ep16_deepseek_agentx.pt" ./agx_master10.sh $RUN 16 "82 83" 2 "$PTS" > $L/$RUN.out 2>&1
echo "E2M $RUN ended $(date +%T)" >> $L/series.log
