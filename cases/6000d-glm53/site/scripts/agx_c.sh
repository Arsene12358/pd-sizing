#!/bin/bash
# Runs ON the client node. AgentX client (aiperf 0.13.0 in the container toklin-cli) against the router on this node.
#   agx_c.sh ds                      put the downloaded corpus file into the hub cache and load it once with the network off
#   agx_c.sh run TAG N DUR [extra]   one AgentX point: N lanes, DUR seconds of profiling, detached; log logs/agx-TAG.aiperf.log
#   agx_c.sh show TAG                the summary numbers of a finished point
# The point follows the past runs (run_agentx.sh): scenario inferencex-agentx-mvp, corpus 062126, chat endpoint, server
# token counts, streaming, ignore_eos, cache bust on the first-turn prefix, seed 20260707, start window 25-75 %, session
# header. Not available in this aiperf build: --warmup-requests-per-lane and a runtime --trace-idle-gap-cap-seconds
# (the scenario fixes the system idle gap cap at 10 s itself).
W=/root/glm53-wideep; AV=/work/aiperf-venv; REPO=datasets--semianalysisai--cc-traces-weka-062126
REV=23f152f6f0f9399a85901b89a6458def0ef16729; SHA=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
OFF="-e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1"
AIP="-e AIPERF_DATASET_CONFIGURATION_TIMEOUT=3600 -e AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=3600 -e AIPERF_DATASET_MMAP_CACHE_DIR=/work/aiperf_mmap_cache"
case "$1" in
ds)
  R=$W/hfcache/hub/$REPO; mkdir -p $R/refs $R/snapshots/$REV
  [ -f $W/agentx/traces.jsonl ] && mv $W/agentx/traces.jsonl $R/blobs/$SHA
  [ -e $R/snapshots/$REV/traces.jsonl ] || ln -s ../../blobs/$SHA $R/snapshots/$REV/traces.jsonl
  printf %s $REV > $R/refs/main; rm -rf $W/agentx/parts
  ls -laL $R/snapshots/$REV/ | tail -n +2 | cut -c24-90
  docker exec $OFF toklin-cli $AV/bin/python -c "
import time, datasets
t = time.time(); ds = datasets.load_dataset('semianalysisai/cc-traces-weka-062126', split='train')
print('ROWS', len(ds), sorted(ds[0].keys())[:12], round(time.time() - t), 's')" 2>&1 | tail -n 4 | cut -c1-400;;
run)
  TAG=$2; N=$3; DUR=$4; shift 4
  # a file stress/skip.TAG on this node makes the point a no-op: no client is started and the result marker is written at once,
  # so a queue that has this point in its list moves on (used to withdraw a queued point without touching the running queue)
  if [ -f $W/stress/skip.$TAG ]; then mkdir -p $W/out/agentx/$TAG; echo '{"skipped": true}' > $W/out/agentx/$TAG/.aiperf_results_ready.json; echo "skipped $TAG $(date +%T)"; exit 0; fi
  docker exec toklin-cli bash -c "mkdir -p /work/out/agentx/$TAG /work/aiperf_mmap_cache"
  docker exec -d $OFF $AIP toklin-cli bash -c "exec $AV/bin/aiperf profile --scenario inferencex-agentx-mvp --url http://127.0.0.1:29000 --model /root/models/GLM-5.3-Flash-NVFP4 --tokenizer local/glm53-tok --endpoint-type chat --public-dataset semianalysis_cc_traces_weka_062126 --concurrency $N --use-server-token-count --streaming --extra-inputs ignore_eos:true --cache-bust first_turn_prefix --benchmark-duration $DUR --random-seed 20260707 --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 --max-context-length 1048576 --session-header x-session-id --artifact-dir /work/out/agentx/$TAG --ui none --no-gpu-telemetry --no-server-metrics $* > /work/logs/agx-$TAG.aiperf.log 2>&1"
  echo "started $TAG N=$N DUR=$DUR $(date +%T)";;
show)
  docker exec toklin-cli python3 -c "
import json, glob, sys
f = glob.glob('/work/out/agentx/$2/**/profile_export_aiperf.json', recursive=True)
if not f: sys.exit('no export yet')
j = json.load(open(f[0])); r = j.get('records', j)
def g(k):
    v = r.get(k) or {}
    return {x: round(v[x], 2) for x in ('avg', 'p50', 'p90', 'p99') if isinstance(v.get(x), (int, float))} if isinstance(v, dict) else v
for k in ('output_token_throughput', 'request_throughput', 'request_count', 'time_to_first_token', 'inter_token_latency', 'request_latency', 'output_sequence_length', 'input_sequence_length', 'error_request_count', 'overall_usage_prompt_cache_read_pct', 'theoretical_prefix_cache_hit', 'tokens_in_flight', 'output_token_throughput_per_user'):
    print(k, g(k))
print('duration', j.get('benchmark_duration') or (j.get('input_config') or {}).get('benchmark_duration'))" 2>&1 | cut -c1-400;;
esac
