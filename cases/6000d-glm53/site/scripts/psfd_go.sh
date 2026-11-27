#!/bin/bash
# Runs ON the jump host, detached. Prefill single stress in the full stack with a loaded decode engine, with the
# engines of the 15 ms end-to-end runs of 2026-11-27 (e2m_go.sh; same flags as psf_go.sh): two PP4 on 86 + DEP16 with the
# DeepGEMM-based mega kernel on 82 + 83. psfd_levels.sh does the work; it waits for a running chain to end first.
# PHASES: see psfd_levels.sh. Each loaded phase names the per-card batch B, the decode curve's TPOT at B (ms, from the curve
# file of the decode single stress) and the replay's mean context in decode at that level (stage1.json, ctx_in_decode).
# usage: psfd_go.sh RUN SETFILE "PHASES"
RUN=$1; SETF=$2; PH=$3
[ -n "$RUN" ] && [ -s "$SETF" ] && [ -n "$PH" ] || { echo "usage: psfd_go.sh RUN SETFILE \"PHASES\""; exit 2; }
cd /root/toklin-glm53/stress
PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" HICACHE=150 GRP=1 FP8D=2 DXENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root" XARGS="--init-expert-location /work/placement/ep16_deepseek_agentx.pt" DUR=60 SKIP=15 TOL=0.05 WARMC=2 LOADC=8 LOADPACE=5 CTXTOL=0.05 LOADWAIT=300 ./psfd_levels.sh $RUN 16 "82 83" 86 $SETF "$PH"
echo "PSFD_GO $RUN ended $(date +%T)" >> /root/toklin-glm53/logs/series.log
