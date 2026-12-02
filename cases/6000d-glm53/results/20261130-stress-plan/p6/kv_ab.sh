#!/bin/bash
# 总控 11-30 晚派的：P 开 KV 事件掉不掉吞吐（≤ 1 % 算过），084 上两个 PP4（现成树，不带存储），tck 的做法（nsp_run2.sh ATTACH=1，pset_pp4_fs440.json，在途 20），
# D 借 082 上 #1 那台 pfab-d（只收 1 个输出 token 的请求，负载很小）。两臂：off（没有 kvev.on）→ on（084 上 touch kvev.on）。
# 开始条件：084 卡空，并且 kv.go 存在（prefill 确认它在 084 上的导张量已停后我 touch）。01:00 前交还 084。在 079 上脱离运行。
set -u
S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
PN=84; IPP=10.33.1.$PN; DT=pfab-d; DN=82
say() { echo "KVAB $* $(date +%T)" >> $L/series.log; }
cd $S; say "armed: waits for kv.go and a free 084"
for i in $(seq 1 720); do [ -f $T/kv.go ] && break; sleep 10; done
[ -f $T/kv.go ] || { say "no go file in 2 h: STOPPED, nothing started"; exit 1; }
v=$($H root@$IPP "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || { say "084 not free (${v:-?} MiB): STOPPED"; exit 1; }
[ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://10.33.1.$DN:30000/health)" = 200 ] || { say "decode $DT on $DN not healthy: STOPPED"; exit 1; }
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
for A in off on; do
  if [ $A = on ]; then $H root@$IPP "touch $NS/kvev.on"; else $H root@$IPP "rm -f $NS/kvev.on"; fi
  EN=kvab-$A-p$PN; say "arm $A: boot P on $PN (kvev.on $( [ $A = on ] && echo present || echo absent))"
  (L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048" PXTRA="$PX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
  ok=0; for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && { ok=1; break; }; sleep 10; done
  [ $ok = 1 ] || { say "arm $A: P not healthy: SKIPPED"; continue; }
  say "arm $A: kv-events in the engine args: $($H root@$IPP "grep -c 'kv-events-config' /root/glm53-wideep/logs/$EN-a.node0.args /root/glm53-wideep/logs/$EN-b.node0.args 2>/dev/null | tr '\n' ' '")"
  ATTACH=1 L3=0 EN=$EN DT=$DT DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DUR=120 SKIP=15 TOL=-1 ./nsp_run2.sh kvab-$A $PN pset_pp4_fs440.json "20 20" > $L/kvab-$A.nsp.out 2>&1 < /dev/null
  say "arm $A: $(grep "NSP kvab-$A in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine: engine-log tok\/s \([0-9.]*\).*errors \([0-9]*\).*/\1:\2(err \3)/' | tr '\n' ' ')"
done
$H root@$IPP "rm -f $NS/kvev.on; $NS/node2.sh stop" > /dev/null 2>&1
say "END: 084 stopped, kvev.on removed"
