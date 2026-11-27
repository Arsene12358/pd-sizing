#!/bin/bash
# Runs ON the jump host, detached. End-to-end AgentX runs of the sizing work on the decode configuration with the
# enlarged KV pool (2026-11-25): boots the stack, runs the points, stops everything and collects the logs in runs/RUN.
#   prefill: PENG PP4 engines on 086 (agx_p2.sh: 240 device state slots, host-memory tier 130 GB per stage), PENG = 1 or 2
#   decode : one DEP-N engine on DNODES through agx_d3.sh (RING=1 = draft KV page ring, KV pool left to the engine: MTT cap)
#   router : agx_r2.sh (session_aware; decode rank policy RPOL, default least_in_flight), client agx_c.sh (aiperf 0.13.0)
# Points "TAG:LANES:SECONDS ..." run one after another on the same stack (prefill caches emptied before each).
# environment: RING (1), MTT (8000000), RES (16384), XARGS (extra decode serve args), RPOL / RXTRA (router), DTAG (agxd7),
#              PXENV / DXENV (extra engine environment of the prefill / decode engines, e.g. PXENV=SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1)
# agx_master8.sh (2026-11-25) = agx_master7.sh plus PXARGS (extra serve arguments of the prefill engines, e.g.
#   PXARGS="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.25") and HICACHE (GB of host tier per stage, default 130).
# agx_master9.sh (2026-11-25) = agx_master8.sh booting the decode engine with agx_d5.sh, i.e. with the decode kernel switches of the
#   single stresses dsf8 / dsf16: GRP (1 = sparse-attention grouping patch) and FP8D (1 = block-FP8 copies of the four larger dense
#   projections; 2 = the same and the BF16 originals released), plus BMAX (max running requests per decode rank, default 20).
# agx_master10.sh (2026-11-25 night) = agx_master9.sh with the prefill engines on MORE THAN ONE node: PNODES (default "86") lists the prefill nodes,
#   two PP4 engines each (ports 30000 and 30300), booted in parallel with agx_p2.sh (tag agx-t on 86, agx-tNN on node NN). PENG = 1 keeps the single
#   engine 86:30000 in the router; any other PENG puts every engine of PNODES in the router. Client and router stay on 86.
# usage: [PNODES="86 84"] [GRP=1] [FP8D=1] agx_master10.sh RUN N "decode nodes" PENG "TAG:LANES:SECONDS ..."
. "$(dirname "$0")/site.env"          # NET (address prefix of the nodes), KEY (API key of the engines), OTHERS_OK (containers of other users to tolerate)
RUN=$1; N=$2; DNODES=$3; PENG=$4; PTS=$5
# a points file written before the queue reaches this run replaces the points of the command line (lets a queued run be re-planned without touching the running queue)
[ -s /root/toklin-glm53/stress/pts.$RUN ] && PTS=$(cat /root/toklin-glm53/stress/pts.$RUN)
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; D0=$(echo $DNODES | cut -d" " -f1); DTAG=${DTAG:-agxd9}
PNODES=${PNODES:-86}; P1="http://$NET.86:30000"; P2=""; for n in $PNODES; do P2="$P2 http://$NET.$n:30000 http://$NET.$n:30300"; done; P2=$(echo $P2)
[ "$PENG" = 1 ] && PU="$P1" || PU="$P2"
say() { echo "MASTER10 $RUN $* $(date +%T)" >> $L/series.log; }
[ -f $S/skip.$RUN ] && { say "skipped (stress/skip.$RUN present): STOPPED, nothing started"; exit 0; }
say "armed: DEP$N on [$DNODES], prefill nodes [$PNODES] ($(echo $PU | wc -w) engine(s) in the router), points [$PTS], ring ${RING:-1}, router policy ${RPOL:-least_in_flight} ${RXTRA:-}, prefill env [${PXENV:-}], prefill extra args [${PXARGS:-}], host tier ${HICACHE:-130} GB per stage, decode grouping ${GRP:-1}, dense FP8 ${FP8D:-1}, decode extra args [${XARGS:-}]"
for n in $DNODES $PNODES; do $H root@$NET.$n "/root/glm53-wideep/stress/node.sh stop" > /dev/null 2>&1; done; sleep 20
for n in $DNODES $PNODES; do
  v=$($H root@$NET.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  o=$($H root@$NET.$n "docker ps --format {{.Names}} | grep -v '^toklin-$OTHERS_OK' | tr '\n' ' '")
  [ "${v:-99999}" -le 1000 ] && [ -z "$o" ] || { say "node $n is not free (${v:-?} MiB, other containers [$o]): STOPPED, nothing started"; exit 1; }
done
for n in $PNODES; do
  t=agx-t$n; [ "$n" = 86 ] && t=agx-t
  (XENV="${PXENV:-}" PXTRA="--enable-hierarchical-cache --hicache-size ${HICACHE:-130} ${PXARGS:-}" $S/agx_p2.sh $t $n 240 9000000 0.85 32 >> $L/agx_master10.out 2>&1) &
  sleep 5
done; wait
XENV="${DXENV:-}" RING=${RING:-1} GRP=${GRP:-1} FP8D=${FP8D:-1} $S/agx_d5.sh $DTAG $N "$DNODES" ${BMAX:-20} ${MTT:-8000000} 3.45 ${RES:-16384} ${XARGS:-} >> $L/agx_master10.out 2>&1
grep -q "AGXD $DTAG .*READY" $L/series.log || { say "decode engine not ready: $(grep "AGXD $DTAG \|BLOCKED agx_d $DTAG" $L/series.log | tail -n 1 | cut -c1-240): STOPPED"; exit 1; }
for i in $(seq 1 60); do
  ok=1; for u in $P2 http://$NET.$D0:30000; do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $u/health)" = 200 ] || ok=0; done
  [ $ok = 1 ] && break; sleep 10
done
[ $ok = 1 ] || { say "engines not healthy after 10 min: STOPPED"; exit 1; }
say "stack up: $(grep "AGXD $DTAG " $L/series.log | tail -n 1 | cut -c1-200)"
PURLS="$PU" $S/agx_chain5.sh 86 $D0 "router=$(echo $PU | tr ' ' ',') $PTS" stop $RUN "$DNODES" "$PNODES" >> $L/agx_master10.out 2>&1
say "done: engines stopped, logs in runs/$RUN"
