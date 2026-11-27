#!/bin/bash
# Runs ON the jump host, detached. THE prefill single stress of the sizing method, one entry point (2026-11-27):
# one boot, one warm pass, levels of requests in flight until the token throughput no longer rises. Nothing else: no load on
# the decode engine, no control phases, never more than one decode engine (user rule 2026-11-27).
#   DATTACH=1 (default)  the prefill engines of the end-to-end stack with ONE decode engine attached, idle (psf_levels.sh):
#                        every request is paired prefill + decode, so the KV hand-over is part of the measurement. 3 nodes,
#                        about 30 min. Table: code/pdsize/ptable_psf.py (levels by requests INSIDE the engine, hand-over time).
#   DATTACH=0            one prefill engine alone, no decode engine (psb_levels.sh + pfboot_sa2.sh). 1 node, about 16 min.
#                        Table: code/pdsize/ptable_psb.py. It is not the end-to-end engine: no PD mode (so another expert kernel
#                        path and no hand-over), first-come-first-served, one engine on the node, prefixes kept in the GPU
#                        pool. Its saturated token throughput read 7 % above the attached one (27,490 against 25,656 per PP4).
# usage: [DATTACH=1] DUR=60 SKIP=15 TOL=0.05 [PXENV=..] [HICACHE=150] pstress.sh RUN PNODE SETFILE "LEVELS" [N "decode nodes"]
#   DATTACH=1 also takes PXARGS, DXENV, XARGS, GRP, FP8D, WARMC (see psf_levels.sh) and needs N and the decode nodes;
#   DATTACH=0 passes PXENV as XENV and HICACHE as HIC to psb_levels.sh.
RUN=$1; PN=$2; SETF=$3; LV=$4; N=$5; DN=$6; S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs
[ -n "$RUN" ] && [ -n "$PN" ] && [ -s "$SETF" ] && [ -n "$LV" ] || { echo "usage: [DATTACH=1] DUR=.. SKIP=.. TOL=.. pstress.sh RUN PNODE SETFILE \"LEVELS\" [N \"decode nodes\"]"; exit 2; }
cd $S
case "${DATTACH:-1}" in
  1) [ -n "$N" ] && [ -n "$DN" ] || { echo "DATTACH=1 needs N and the decode nodes"; exit 2; }
     echo "PSTRESS $RUN decode engine attached (DATTACH=1): psf_levels.sh $(date +%T)" >> $L/series.log
     exec $S/psf_levels.sh $RUN $N "$DN" $PN $SETF "$LV";;
  0) echo "PSTRESS $RUN prefill engine alone (DATTACH=0): psb_levels.sh $(date +%T)" >> $L/series.log
     XENV="${PXENV:-}" HIC=${HICACHE:-130} exec $S/psb_levels.sh $RUN $PN $SETF "$LV";;
  *) echo "DATTACH must be 1 or 0"; exit 2;;
esac
