#!/bin/bash
# Runs ON the jump host, detached. Prefill single stress in the full stack with the engines of the 15 ms end-to-end
# runs of 2026-11-27 (e2m_go.sh): two PP4 on 86 (host-only checkpoints, shortest-prefill-first aging 0.05, host tier 150 GB)
# + DEP16 on 82 + 83 with the DeepGEMM-based mega kernel (AgentX placement table, grouping, dense FP8 released). No router,
# no official client: psf_levels.sh pairs the requests itself. Waits for a running end-to-end chain to end first.
# usage: psf_go.sh RUN SETFILE "LEVELS"
RUN=$1; SETF=$2; LV=$3
[ -n "$RUN" ] && [ -s "$SETF" ] && [ -n "$LV" ] || { echo "usage: psf_go.sh RUN SETFILE \"LEVELS\""; exit 2; }
cd /root/toklin-glm53/stress
PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" HICACHE=150 GRP=1 FP8D=2 DXENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root" XARGS="--init-expert-location /work/placement/ep16_deepseek_agentx.pt" DUR=60 SKIP=15 TOL=0.05 WARMC=2 ./psf_levels.sh $RUN 16 "82 83" 86 $SETF "$LV"
echo "PSF_GO $RUN ended $(date +%T)" >> /root/toklin-glm53/logs/series.log
