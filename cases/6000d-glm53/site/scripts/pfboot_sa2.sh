#!/bin/bash
# Runs ON the jump host. ONE STANDALONE prefill engine on a node for the prefill single stress of the sizing work
# (2026-11-24, step 2): pipeline parallel over N GPUs (4 = PP4 on GPUs 0-3, 8 = PP8 on GPUs 0-7), NO PD arguments (no
# --disaggregation-*): the engine answers /generate itself and writes its own prefix cache. Everything else as the prefill
# engines of the end-to-end runs (agx_p2.sh / pfboot.sh): the four prefill patches, chunk 4096, prefix cache with the
# host-memory tier, no speculative algorithm, no prefill CUDA graph, decode CUDA graph off (as a PD prefill engine has it).
# Known difference from the PD prefill engine: the SM12x W4A4 expert kernel is admitted only in PD prefill mode
# (modelopt_quant.py: disaggregation_mode == 'prefill'), so the experts run on FlashInfer cutlass_fused_moe here (same NVFP4
# precision; measured in PD mode 7.02 against 7.23 requests/s). Only the container toklin-dep is touched.
# usage: [HIC=130] pfboot_sa.sh TAG NODE N [SLOTS] [MTT] [MEMF] [BMAX]
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
TAG=$1; NODE=$2; N=$3; SLOTS=${4:-240}; MTT=${5:-9000000}; MEMF=${6:-0.85}; BMAX=${7:-32}
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; IP=$NET.$NODE
say() { echo "$* $(date +%T)" | tee -a $L/series.log; }
[ "$NODE" = 81 ] && { say "BLOCKED pfboot_sa $TAG: node 81 is not to be used"; exit 1; }
names=$($H root@$IP "docker ps --format {{.Names}} | grep -v '^toklin-$OTHERS_OK' | tr '\n' ' '")
[ -n "$names" ] && { say "BLOCKED pfboot_sa $TAG node $NODE: other containers [$names]"; exit 1; }
T="SGLANG_PP_COMM_OVERLAP=1 SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1 SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1"
[ "$N" = 4 ] && T="SGLANG_PP_LAYER_PARTITION=12,11,11,11 $T"
W="SGLANG_PREFILL_FP8_PROJ_SHAPES=24896x4096,4096x8192,4096x4096,4096x2048,4096x16384,16384x1536 SGLANG_DSA_TILELANG_FP8_PREFILL_WIDE_BLOCK=1"
X="$T $W SGLANG_KDA_PREFILL_FLASHINFER_SM120=1 SGLANG_MOE_PREFILL_FLASHINFER_SM120_W4A4=1 ${XENV:-}"
RENV="PYTHONPATH=/work/sglang-pr/python NCCL_GIN_TYPE=3 NCCL_CUMEM_ENABLE=1 SGLANG_LOG_MS=1 SGLANG_ENABLE_METRICS_DP_ATTENTION=1"
up=$($H -o ServerAliveInterval=30 root@$IP "docker kill toklin-dep >/dev/null 2>&1; for i in \$(seq 1 150); do [ \"\$(docker inspect -f '{{.State.Running}}' toklin-dep 2>/dev/null)\" = false ] && break; sleep 2; done; docker start toklin-dep >/dev/null 2>&1; for i in \$(seq 1 60); do docker exec toklin-dep true 2>/dev/null && { echo 1; break; }; sleep 2; done")
[ "$up" = 1 ] || { say "BLOCKED pfboot_sa $TAG: container toklin-dep does not start on node $NODE"; exit 1; }
scp -q -o BatchMode=yes $S/pnode.sh root@$IP:$NS/pnode.sh || { say "BLOCKED pfboot_sa $TAG: pnode.sh not copied"; exit 1; }
$H root@$IP "PORT=30000 BASE_GPU=0 TPN=1 ENVS='$RENV $X' bash $NS/pnode.sh serve $TAG pp $N --max-running-requests $BMAX --cuda-graph-max-bs-decode $BMAX --cuda-graph-backend-decode disabled --disable-prefill-cuda-graph --max-mamba-cache-size $SLOTS --chunked-prefill-size 4096 --dtype bfloat16 --mem-fraction-static $MEMF --max-total-tokens $MTT --mamba-ssm-dtype float32 --decode-log-interval 1 --admin-api-key $KEY --enable-cache-report --enable-hierarchical-cache --hicache-size ${HIC:-130} ${SAX:-}" > /dev/null
R=$($H root@$IP "$NS/wait_ready.sh /root/glm53-wideep/logs/$TAG.node0.log ${READY:-900} 30000" | head -n 4 | tr '\n' ' ')
say "PFBOOT_SA $TAG pp N=$N node $NODE standalone slots $SLOTS mtt $MTT memf $MEMF bmax $BMAX hic ${HIC:-130}: $R"
say "POOL $TAG $($H root@$IP "grep -o 'max_total_num_tokens=[0-9]*\|max_running_requests is capped[^.]*\|Mamba Cache is allocated[^,]*,[^,]*,[^,]*\|Memory pool end. avail mem=[0-9.]* GB' /root/glm53-wideep/logs/$TAG.node0.log | sort -u | tr '\n' ';' | cut -c1-600")"
