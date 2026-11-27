#!/bin/bash
# Runs ON the jump host. Decode side of the AgentX end-to-end run: one DEP-N engine with DFLASH in PD decode
# mode, flags of runpd.sh (the 1P1D runs of record) with these differences: no start gate; the idle-rank fix ON (a rank
# without requests keeps the others in the CUDA graph); the pairing bypass ON (accepts the draft-less PP4 prefill engines);
# acceptance length pinned to ACC as in the published AgentX runs (SGLANG_SIMULATE_ACC_*); --num-reserved-decode-tokens RES
# (AgentX outputs are long); --enable-cache-report. Only the container toklin-dep is touched.
# agx_d3.sh (2026-11-24 night) = agx_d.sh plus the DFLASH draft KV page ring: RING=1 applies dflash_fa4_page_ring.diff after the
# usual code-level checks, sets SGLANG_DFLASH_FA4_DRAFT_KV_RING=1 and adds --speculative-draft-window-size ${WIN:-2048};
# RING=0 (default) removes the patch first and boots exactly as agx_d.sh. ACC=nat boots without the pinned acceptance.
# The page ring is valid only with the prefix cache off (--disable-radix-cache, as here): it does not apply the per-request floor.
# agx_d5.sh (2026-11-25) = agx_d4.sh with a second version of the dense FP8 patch (installer fp8dver2.sh / nodefp8d2.sh, states off / v1 / v2):
#   FP8D=2 = FP8D=1 plus the BF16 weights of the listed shapes are RELEASED after their FP8 copies are built (MIN_ROWS = 1 means no
#   batch uses them), which gives their memory to the KV pool. Check on every rank: "Load weight end" memory about 10.5 GB lower.
# agx_d4.sh (2026-11-25) = agx_d3.sh plus two decode kernel switches, each checked by file digest on every node:
#   GRP=1  sparse-attention grouping patch (dsa_decode_group_divisors.diff) + SGLANG_DSA_TILELANG_ALL_DIVISOR_GROUPS=1
#   FP8D=1 block-FP8 copies of the dense BF16 projections (dense_fp8_proj_decode.diff), shapes FP8SHAPES, used from 1 row
# The dense FP8 patch touches environ.py, which the pairing-bypass check fingerprints, so it is removed first and put back last.
# XENV = extra engine environment. usage: [RING=1] [GRP=1] [FP8D=1] [WIN=2048] agx_d5.sh TAG N "nodes" BMAX MTT ACC [RES] [extra serve args]   (FP8D=0|1|2)
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
TAG=$1; N=$2; NODES=$3; BMAX=$4; MTT=$5; ACC=$6; RES=${7:-16384}; shift 7 2>/dev/null || shift $#
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; W=/root/glm53-wideep
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"
N0=$(echo $NODES | cut -d" " -f1); K=$(echo $NODES | wc -w); IP0=$NET.$N0
fail() { echo "BLOCKED agx_d $TAG: $* $(date +%T)" | tee -a $L/series.log; exit 1; }
case " $NODES " in *" 81 "*) fail "node 81 is not to be used";; esac
F0=$($S/fp8dver2.sh off $NODES | tr '\n' ' '); echo "$TAG fp8dec-off $(date +%T): $F0" >> $L/runq.ver
[ "$(echo "$F0" | grep -o ': fp8dec off ' | wc -l)" -eq "$(echo $NODES | wc -w)" ] || fail "dense FP8 patch state: $F0"
R0=$($S/ringver.sh off $NODES | tr '\n' ' '); echo "$TAG ring-off $(date +%T): $R0" >> $L/runq.ver
[ "$(echo "$R0" | grep -o ': ring off ' | wc -l)" -eq "$(echo $NODES | wc -w)" ] || fail "ring patch state: $R0"
for x in $NODES; do
  names=$($H root@$NET.$x "docker ps --format {{.Names}} | grep -v '^toklin-$OTHERS_OK' | tr '\n' ' '")
  mem=$($H root@$NET.$x "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  if [ -n "$names" ] || [ "${mem:-99999}" -gt 1000 ]; then fail "node $x busy: [$names] $mem MiB"; fi
done
V=$($S/setver.sh v4 $NODES | tr '\n' ' '); echo "$TAG v4 $(date +%T): $V" >> $L/runq.ver
[ "$(echo "$V" | grep -o ': v4 620a6ced76 bd14c2a8c1' | wc -l)" -eq "$K" ] || fail "code level: $V"
G=$($S/gatever.sh off $NODES | tr '\n' ' '); echo "$TAG gate $(date +%T): $G" >> $L/runq.ver
[ "$(echo "$G" | grep -o ': gate off 15c28a004a c549c04200' | wc -l)" -eq "$K" ] || fail "gate patch: $G"
I=$($S/idlever.sh on $NODES | tr '\n' ' '); echo "$TAG idlefix $(date +%T): $I" >> $L/runq.ver
[ "$(echo "$I" | grep -o ': idlefix on c00a996595' | wc -l)" -eq "$K" ] || fail "idle fix: $I"
Y=$($S/bypver.sh on $NODES | tr '\n' ' '); echo "$TAG bypass $(date +%T): $Y" >> $L/runq.ver
[ "$(echo "$Y" | grep -o ': bypass on 4ea5fdabc6 aa8ae885b6' | wc -l)" -eq "$K" ] || fail "bypass patch: $Y"
RX=""; RE=""
if [ "${RING:-0}" = 1 ]; then
  R1=$($S/ringver.sh on $NODES | tr '\n' ' '); echo "$TAG ring-on $(date +%T): $R1" >> $L/runq.ver
  [ "$(echo "$R1" | grep -o ': ring on c48ce72de3 5ce8c1b2cb 5c2f456301 874ff0ed86' | wc -l)" -eq "$K" ] || fail "ring patch: $R1"
  RX="--speculative-draft-window-size ${WIN:-2048}"; RE="SGLANG_DFLASH_FA4_DRAFT_KV_RING=1 SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1"   # the second one makes a refused ring fatal at boot
fi
GE=""
if [ "${GRP:-0}" = 1 ]; then
  Q=$($S/grpver.sh on $NODES | tr '\n' ' '); echo "$TAG grouping $(date +%T): $Q" >> $L/runq.ver
  [ "$(echo "$Q" | grep -o ': grouping on 7a30790c28' | wc -l)" -eq "$K" ] || fail "grouping patch: $Q"
  GE="SGLANG_DSA_TILELANG_ALL_DIVISOR_GROUPS=1"
fi
if [ "${FP8D:-0}" != 0 ]; then
  case "$FP8D" in 1) FV=v1; FDIG="bdc19dc2bb 965efedff0";; 2) FV=v2; FDIG="4745acafed 0eebcd209a";; *) fail "FP8D must be 0, 1 or 2";; esac
  Q=$($S/fp8dver2.sh $FV $NODES | tr '\n' ' '); echo "$TAG fp8dec $(date +%T): $Q" >> $L/runq.ver
  [ "$(echo "$Q" | grep -o ": fp8dec $FV $FDIG" | wc -l)" -eq "$K" ] || fail "dense FP8 patch: $Q"
  GE="$GE SGLANG_PREFILL_FP8_PROJ_SHAPES=${FP8SHAPES:-24896x4096,4096x8192,4096x16384,16384x1536} SGLANG_PREFILL_FP8_PROJ_MIN_ROWS=1"
fi
for n in $NODES; do scp -q -o BatchMode=yes $S/ib_map.json root@$NET.$n:$W/ib_map.json || fail "ib map not copied to $n"; done
RENV="PYTHONPATH=/work/sglang-pr/python NCCL_GIN_TYPE=3 NCCL_CUMEM_ENABLE=1 SGLANG_LOG_MS=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1"
PDENV="SGLANG_DISAGGREGATION_WAITING_TIMEOUT=14400 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=14400 SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=120 MC_GID_INDEX=3 SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1"
BENV="SGLANG_DISAGG_DECODE_ALLOW_DRAFTLESS_PREFILL=1 SGLANG_SIMULATE_ACC_LEN=$ACC SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"
[ "$ACC" = nat ] && BENV="SGLANG_DISAGG_DECODE_ALLOW_DRAFTLESS_PREFILL=1"
BENV="$BENV $RE $GE ${XENV:-}"
DFP="--speculative-algorithm DFLASH --speculative-draft-model-path /work/models/GLM-5.3-Flash-DFlash2-hf --speculative-draft-attention-backend fa4 --speculative-num-draft-tokens 6"
PDX="--disaggregation-transfer-backend mooncake --disaggregation-bootstrap-port 8998 --disaggregation-ib-device /work/ib_map.json"
OBS="--decode-log-interval 1 --expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 4096 --admin-api-key $KEY"
for n in $NODES; do $H root@$NET.$n "$NS/node.sh stop" >/dev/null 2>&1; done; sleep 3
r=0
for n in $NODES; do
  $H root@$NET.$n "ENVS='$RENV $PDENV $BENV' A2A=flashinfer_rdma $NS/node.sh serve $TAG $N $K $r $IP0 $BMAX --disable-prefill-cuda-graph --disable-radix-cache --max-mamba-cache-size $((N * (BMAX + 8))) --chunked-prefill-size $((N * 1024)) --dtype bfloat16 --flashinfer-rdma-max-tokens-per-rank $((BMAX * 6)) $DFP --enable-linear-replayssm-spec --mem-fraction-static 0.9 --max-total-tokens $MTT $OBS --disaggregation-mode decode $PDX --num-reserved-decode-tokens $RES --disaggregation-decode-extra-slots 8 --enable-cache-report $RX $*" >/dev/null
  r=$((r + 1))
done
R=$($H root@$IP0 "$NS/wait_ready.sh $W/logs/$TAG.node0.log ${READY:-900}" | head -n 3 | tr '\n' ' ')
P=$($H root@$IP0 "grep -o 'max_total_num_tokens=[0-9]*' $W/logs/$TAG.node0.log | head -n 1")
echo "AGXD $TAG N=$N nodes $NODES BMAX $BMAX acc $ACC reserved $RES ring ${RING:-0} grouping ${GRP:-0} fp8dense ${FP8D:-0}: $R $P $(date +%T)" | tee -a $L/series.log
