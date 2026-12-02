#!/bin/bash
# kvoh.sh 用的路由器 = a2_router.sh 加 LOGN（日志名，默认和 a2_router.sh 一样），免得盖掉 11-30 晚 A2 的路由器日志。
# 原说明：A2（缓存感知路由的实机单压）的路由器。在客户端节点（086）上跑，容器 toklin-cli。照 e2e 的 agx_r2.sh，改了三处：
#   去掉 --no-tokenizer（前端修法，路由器自己分词）；POLICY 二选一；cache_aware 时加门槛（kvcache README 8.7）。
# 用法：a2_router.sh DNODE start|stop session_aware|cache_aware "http://P_a http://P_b"
D=$1; POL=$3; PU=$4
# 分词器：--tokenizer-path 要给 tokenizer.json 文件（目录或模型目录都起不来），照 e2e 的 agx_r2.sh（fx1 前端修法，router_tok.on 那一支）
TK="--tokenizer-path /work/tok/glm53/tokenizer.json"
docker exec toklin-cli sh -c 'mkdir -p /work/tok/glm53 && cp -n /root/models/GLM-5.3-Flash-NVFP4/*.json /root/models/GLM-5.3-Flash-NVFP4/*.jinja /work/tok/glm53/ 2>/dev/null; true'
docker exec toklin-cli bash -c 'for p in /proc/[0-9]*; do grep -qa 'bin/sgl-route[r]' $p/cmdline 2>/dev/null && kill ${p#/proc/}; done; true'
[ "$2" = stop ] && exit 0
case "$POL" in
  session_aware) PP="--policy session_aware --session-id-header x-session-id --session-idle-secs 28800" ;;
  cache_aware)   PP="--policy cache_aware --cache-affinity-min-matched-tokens ${CA_TH:-8192}" ;;
  *) echo "BLOCKED a2_router: policy $POL"; exit 1 ;;
esac
sleep 2
docker exec -d -e SGLANG_ROUTER_MAX_BODY_BYTES=268435456 toklin-cli bash -c "exec /opt/sglang/bin/sgl-router --host 0.0.0.0 --port 29000 --model-id /root/models/GLM-5.3-Flash-NVFP4 $TK --worker-urls $PU http://10.33.1.$D:30000 $PP --dp-aware --dp-rank-policy least_in_flight --request-timeout-secs 10800 --stream-idle-timeout-secs 10800 --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0 --log-level info ${RXTRA:-} > /work/logs/${LOGN:-a2.router.$POL}.log 2>&1"
rr=000; for i in $(seq 1 60); do rr=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:29000/readyz); [ "$rr" = 200 ] && break; sleep 3; done
echo "A2ROUTER $POL tokenizer [$TK] readyz $rr $(docker exec toklin-cli grep -c 'kv-events: subscribing' /work/logs/${LOGN:-a2.router.$POL}.log) subscribing lines"
