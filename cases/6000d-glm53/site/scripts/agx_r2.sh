#!/bin/bash
# Runs ON the client node. agx_r.sh for prefill engines on more than one node: the prefill engines are given as URLs.
# Router of the AgentX end-to-end run, in the container toklin-cli. A session (header x-session-id) stays on the prefill
# engine it was first placed on. RPOL = decode rank policy of the router (default least_in_flight), RXTRA = extra flags.
# usage: agx_r2.sh DNODE start|stop "http://ip:port http://ip:port ..."
NET=${NET:-10.0.0}          # address prefix of the nodes: a placeholder, set your own (as in site.env)
D=$1; PU=$3
docker exec toklin-cli bash -c 'for p in /proc/[0-9]*; do grep -qa 'bin/sgl-route[r]' $p/cmdline 2>/dev/null && kill ${p#/proc/}; done; true'
[ "$2" = stop ] && exit 0
sleep 2
docker exec -d -e SGLANG_ROUTER_MAX_BODY_BYTES=268435456 toklin-cli bash -c "exec /opt/sglang/bin/sgl-router --host 0.0.0.0 --port 29000 --model-id /root/models/GLM-5.3-Flash-NVFP4 --no-tokenizer --worker-urls $PU http://$NET.$D:30000 --policy session_aware --session-id-header x-session-id --session-idle-secs 14400 --dp-aware --dp-rank-policy ${RPOL:-least_in_flight} --request-timeout-secs 10800 --stream-idle-timeout-secs 10800 --stale-request-timeout-secs 14400 --retry-max-attempts 1 --disable-circuit-breaker --shutdown-drain-secs 0 --log-level info ${RXTRA:-} > /work/logs/agx.router.log 2>&1"
rr=000; for i in $(seq 1 40); do rr=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:29000/readyz); [ "$rr" = 200 ] && break; sleep 3; done
echo "ROUTER readyz $rr policy ${RPOL:-least_in_flight} $(curl -s -m 5 http://127.0.0.1:29000/metrics | grep -E '^sgl_router_workers' | tr '\n' ' ' | cut -c1-200)"
