#!/bin/bash
# Runs ON the jump host. agx_p.sh that also makes sure the container is up after the stop. Prefill side of the AgentX end-to-end run: two PP4 engines on NODE (GPUs 0-3 and 4-7),
# the configuration of record of the prefill line (pfboot.sh / pnode.sh, four prefill patches, receive after forward,
# chunk 4096, prefix cache on, no speculative algorithm) with a LARGE prefix cache: the KV pool is left to the engine's
# own sizing (cap MTT) and the linear-attention state pool is SLOTS. Real PD (no fake bootstrap): a prompt enters the
# cache when its KV transfer to the decode engine succeeds.
# environment: PXTRA = extra serve arguments (e.g. the host-memory cache tier), XENV = extra engine environment
# usage: agx_p2.sh TAG NODE [SLOTS] [MTT] [MEMF] [BMAX]
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
TAG=$1; NODE=$2; SLOTS=${3:-160}; MTT=${4:-9000000}; export MEMF=${5:-0.85}; BMAX=${6:-32}
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; IP=$NET.$NODE
[ "$NODE" = 81 ] && { echo "BLOCKED agx_p2 $TAG: node 81 is not to be used" | tee -a $L/series.log; exit 1; }
T="SGLANG_PP_LAYER_PARTITION=12,11,11,11 SGLANG_PP_COMM_OVERLAP=1 SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1 SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1"
W="SGLANG_PREFILL_FP8_PROJ_SHAPES=24896x4096,4096x8192,4096x4096,4096x2048,4096x16384,16384x1536 SGLANG_DSA_TILELANG_FP8_PREFILL_WIDE_BLOCK=1"
X="$T $W SGLANG_KDA_PREFILL_FLASHINFER_SM120=1 SGLANG_MOE_PREFILL_FLASHINFER_SM120_W4A4=1"
export LAYOUT=pp SPEC=0 CHUNK=4096 RADIX=1 ADMIN_KEY=toklin
BP=$((9000 + $(date +%s) / 7 % 400 * 2))
PX="--max-mamba-cache-size $SLOTS --enable-cache-report ${PXTRA:-}"; X="$X ${XENV:-}"
# Stop every engine in the container and bring the container back. docker restart can return while engines that hold
# hundreds of GB of pinned host memory are still being torn down, and then leaves the container stopped: so kill, wait
# until it is really down, start, and wait until an exec works.
up=$($H -o ServerAliveInterval=30 root@$IP "docker kill toklin-dep >/dev/null 2>&1; for i in \$(seq 1 150); do [ \"\$(docker inspect -f '{{.State.Running}}' toklin-dep 2>/dev/null)\" = false ] && break; sleep 2; done; docker start toklin-dep >/dev/null 2>&1; for i in \$(seq 1 30); do docker exec toklin-dep true 2>/dev/null && break; sleep 2; done; docker exec toklin-dep true 2>/dev/null && echo 1")
[ "$up" = 1 ] || { echo "BLOCKED agx_p2 $TAG: container toklin-dep does not start on node $NODE $(date +%T)" | tee -a $L/series.log; exit 1; }
(PORT=30000 BPORT=$BP BASE=0 ENVX="$X" $S/pfboot.sh $TAG-a 4 $NODE $BMAX $MTT $PX | tail -n 1) &
(sleep 15; PORT=30300 BPORT=$((BP + 1)) BASE=4 ENVX="$X" $S/pfboot.sh $TAG-b 4 $NODE $BMAX $MTT $PX | tail -n 1) &
wait
for t in $TAG-a $TAG-b; do
  echo "POOL $t $($H root@$IP "grep -o 'max_total_num_tokens=[0-9]*\|max_running_requests is capped[^.]*\|Mamba Cache is allocated[^,]*,[^,]*,[^,]*\|Memory pool end. avail mem=[0-9.]* GB' /root/glm53-wideep/logs/$t.node0.log | sort -u | tr '\n' ';'")" | tee -a $L/series.log
done
echo "AGXP_DONE $TAG bootstrap ports $BP $((BP + 1)) $(date +%T)" >> $L/series.log
