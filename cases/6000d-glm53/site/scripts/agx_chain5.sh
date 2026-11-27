#!/bin/bash
# Runs ON the jump host. agx_chain4.sh for prefill engines on more than one node. A ladder of AgentX points on a
# stack that is already up: prefill engines PURLS (environment, HTTP URLs), decode engine with node 0 = DNODE0, router
# (agx_r2.sh) and client (agx_c.sh) on CNODE. Per point: health of every engine, every prefill cache emptied, aiperf
# detached on the client node, every 30 s one sample of the loads of all engines, at the end the summary line in
# logs/series.log. A point "router=URL,URL" restarts the router with these prefill engines only (RPOL / RXTRA pass through).
# A point "rec=DELAY,DUR" arms agx_rec.sh (expert distribution of the decode engine) for the NEXT point.
# A point "rpol=POLICY" sets the router's decode rank policy for the following "router=" points (least_in_flight | round_robin).
# With "stop RUN" the logs are copied to runs/RUN and engines and router are stopped.
# usage: PURLS="http://$NET.86:30000 ..." agx_chain5.sh CNODE DNODE0 "TAG:N:DUR ..." [stop RUN "decode nodes" "prefill nodes"]
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
CN=$1; D0=$2; PTS=$3; ST=$4; RUN=$5; DN=$6; PNS=$7
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; W=/root/glm53-wideep; IPC=$NET.$CN; IPD=$NET.$D0
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; A="Authorization: Bearer $KEY"; REC=""
[ -n "$PURLS" ] || { echo "AGX chain5: PURLS not set $(date +%T)" >> $L/series.log; exit 1; }
for p in $PTS; do
  case "$p" in
    router=*)
      $H root@$IPC "RPOL='${RPOL:-}' RXTRA='${RXTRA:-}' bash $W/stress/agx_r2.sh $D0 start '$(echo ${p#router=} | tr ',' ' ')'" >> $L/agx_chain.log 2>&1
      PURLS=$(echo ${p#router=} | tr ',' ' ')
      echo "AGX router restarted with prefill engines $PURLS: $(tail -n 1 $L/agx_chain.log | cut -c1-200) $(date +%T)" >> $L/series.log; continue;;
    rec=*) REC=${p#rec=}; continue;;
    rpol=*) RPOL=${p#rpol=}; echo "AGX decode rank policy for the next router start: $RPOL $(date +%T)" >> $L/series.log; continue;;
  esac
  TAG=${p%%:*}; r=${p#*:}; N=${r%%:*}; DUR=${r#*:}
  for u in $PURLS http://$IPD:30000; do
    c=$(curl -s -m 8 -o /dev/null -w '%{http_code}' $u/health); [ "$c" = 200 ] || { echo "AGX $TAG ABORT: $u health $c $(date +%T)" >> $L/series.log; break 2; }
  done
  F=""; for u in $PURLS; do F="$F $(curl -s -m 180 -o /dev/null -w '%{http_code}' -X POST -H "$A" $u/flush_cache)"; done
  echo "AGX $TAG start N=$N DUR=$DUR prefill engines $(echo $PURLS | wc -w) flush$F $(date +%T)" >> $L/series.log
  $H root@$IPC "bash $W/stress/agx_c.sh run $TAG $N $DUR" >> $L/agx_chain.log 2>&1
  if [ -n "$REC" ]; then (setsid nohup $S/agx_rec.sh $TAG $D0 ${REC%%,*} ${REC##*,} 10 > $L/agx_rec.$TAG.out 2>&1 < /dev/null &); REC=""; fi
  t0=$(date +%s); : > $L/agx-$TAG.loads.jsonl
  while :; do
    sleep 30
    $H root@$IPC "ls $W/out/agentx/$TAG/.aiperf_results_ready.json" >/dev/null 2>&1 && break
    { printf '{"t": %s, "decode": %s, "p": [' $(date +%s) "$(curl -s -m 8 -H "$A" "http://$IPD:30000/v1/loads?include=core,queues,disagg" || echo null)"
      k=0; for u in $PURLS; do [ $k -gt 0 ] && printf ', '; printf '%s' "$(curl -s -m 8 -H "$A" "$u/v1/loads?include=core,queues" || echo null)"; k=1; done; echo ']}'; } >> $L/agx-$TAG.loads.jsonl
    # no liveness guess: the client writes nothing to its log during profiling; only the result file or the time limit ends the wait
    [ $(( $(date +%s) - t0 )) -gt $((DUR + 14400)) ] && { echo "AGX $TAG TIMEOUT $(date +%T)" >> $L/series.log; break; }
  done
  $H root@$IPC "bash $W/stress/agx_c.sh show $TAG" > $L/agx-$TAG.show 2>&1
  echo "AGX $TAG done $(date +%T): $(tr '\n' ' ' < $L/agx-$TAG.show | cut -c1-900)" >> $L/series.log
done
if [ "$ST" = stop ]; then
  D=/root/toklin-glm53/runs/$RUN; mkdir -p $D/client
  $H root@$IPC "bash $W/stress/agx_r2.sh $D0 stop" >/dev/null 2>&1
  for n in $DN $PNS; do $H root@$NET.$n "$W/stress/node.sh stop" >/dev/null 2>&1; done
  for n in $DN; do mkdir -p $D/node$n; scp -q -o BatchMode=yes "root@$NET.$n:$W/logs/agxd*.node*" root@$NET.$n:$W/logs/smi-$n.log $D/node$n/; done
  for n in $PNS; do mkdir -p $D/prefill$n; scp -q -o BatchMode=yes "root@$NET.$n:$W/logs/agx-*" root@$NET.$n:$W/logs/smi-$n.log $D/prefill$n/; done
  scp -q -o BatchMode=yes root@$IPC:$W/logs/agx.router.log $D/; scp -q -r -o BatchMode=yes root@$IPC:$W/out/agentx $D/client/
  cp $L/agx-*.loads.jsonl $L/agx-*.show $L/agx_chain.log $D/ 2>/dev/null
  grep "^agxd" $L/runq.ver | tail -n 6 > $D/code_level.txt; (cd $S && md5sum agx_*.sh agx_*.py bypass.diff nodebyp.sh bypver.sh idle.diff pfboot.sh pnode.sh node.sh evenmoe_plan2.py) > $D/MANIFEST 2>&1
  du -sh $D | cut -f1 > $D/SIZE
fi
echo "AGXCHAIN_DONE ${RUN:-} $(date +%T)" >> $L/series.log
