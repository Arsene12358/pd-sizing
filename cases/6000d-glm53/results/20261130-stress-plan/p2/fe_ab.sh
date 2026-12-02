#!/bin/bash
# #2（2026-11-30 夜）：D 的前端单压，decode 的运行单 decode/n83/RUNSHEET.md 第 1 节。083 单机 DEP8（副本树 DTREE，decode 先建好），080 两个 PP4（不带存储），
# 086 的路由器（e2e 的 agx_r2.sh，router_tok.on：路由器分词，chat 降级成 /generate），客户端 e2e 的 frontab.py（开环定速）。
# 四组，每组之间只重启 D：G1 stream-interval 1；G2 stream-interval 20；G3 stream-interval 20 + SGLANG_X_FAST_TOKEN_IDS=1；G4 同 G2（ABBA 的尾）。D 的 BMAX 28，和 ndk1 一样。每组 22 / 26 / 30 req/s 各 600 s。
# decode 在 083 主机上自己跑 fecpu.py 和 py-spy，按 series.log 的 "FEAB ... level" 行对时间。
# 在 079 上脱离运行：setsid nohup bash fe_ab.sh RUN > /root/toklin-glm53/tmp_pd-sizing/RUN.out 2>&1 < /dev/null &
set -u
RUN=${1:-feab}; S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; PN=${PN:-80}; DN=${DN:-83}; CLI=86
DTREE=${DTREE:-/work/n2/sglang-pr-dtest/python}; RATES=${RATES:-22,26,30}; SECS=${SECS:-400}; CAPOUT=${CAPOUT:-300}          # decode 选的：每档 400 s，4 组约 2 h 05 min；输出封顶 300
DX="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8"          # 和 ndk1 / fx1 一样（decode 核对过：fold + BV8）
say() { echo "FEAB $RUN $* $(date +%T)" >> $L/series.log; }
bye() { $H root@10.33.1.$CLI "bash $NS/agx_r2.sh $DN stop x" > /dev/null 2>&1; for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped, router stopped"; }
# fx1 16:38 已停（MASTER11 fx1 done / E2T fx1 ended），但 fx1_after.sh 没写 "FX1AFTER done ... nodes free" 那一行（e2e 会话中断），所以不再等那一行，只看下面的显存检查。
cd $S; mkdir -p $T
for n in $DN $PN; do
  v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  o=$($H root@10.33.1.$n "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ "${v:-99999}" -le 1000 ] && [ -z "$o" ] || { say "node $n is not free (${v:-?} MiB, other containers [$o]): STOPPED, nothing started"; exit 1; }
done
# decode 在 fx1 交还后跑 dtree83.sh 建副本树（最后打印 DTREE READY）：等它，最多 40 分钟
for i in $(seq 1 240); do [ -f $T/dtree83.ready ] && break; sleep 10; done          # decode 看到 DTREE READY 后在 079 上 touch /root/toklin-glm53/tmp_pd-sizing/dtree83.ready
$H root@10.33.1.$DN "test -d /root/glm53-wideep/n2/sglang-pr-dtest" || { say "copy tree sglang-pr-dtest missing on $DN after 40 min (decode runs dtree83.sh first): STOPPED"; exit 1; }
$H root@10.33.1.$CLI "touch $NS/router_tok.on; rm -f $NS/router_cache.on"          # 路由器带分词器：fx1_after.sh 最后会删这个文件，所以这里在 fx1 交还之后显式打开，每组起路由器前再确认一次
say "armed: D DEP8 on $DN (tree $DTREE), P two PP4 on $PN (no store), router on $CLI with tokenizer; rates [$RATES] x $SECS s, cap-out $CAPOUT"
(L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1" PXTRA="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05" $S/agx_p3.sh $RUN-p $PN 240 9000000 0.85 32 > $L/$RUN.p.out 2>&1)
k=0
for G in "G1|1|" "G2|20|" "G3|20|SGLANG_X_FAST_TOKEN_IDS=1" "G4|20|"; do          # G4 = G2 再来一遍（ABBA 的尾）
  IFS='|' read -r NAME SI GX <<< "$G"; k=$((k + 1)); [ -f $S/stop.feab ] && { say "stop file present before $NAME"; break; }
  $H root@10.33.1.$DN "$NS/node2.sh stop; rm -f /root/glm53-wideep/dgk/build_root/*/lock" > /dev/null 2>&1; sleep 20
  say "group $NAME: boot D, stream-interval $SI, extra env [$GX]"
  DTREE=$DTREE READY=1200 XENV="$DX $GX" GRP=1 FP8D=2 $S/agx_d6.sh $RUN-$NAME-d 8 "$DN" 28 8000000 4.2 16384 --stream-interval $SI --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN-$NAME.d.out 2>&1
  grep -q "AGXD $RUN-$NAME-d .*READY" $L/series.log || { say "group $NAME: decode not ready: SKIPPED"; continue; }
  [ -n "$GX" ] && say "group $NAME: launch_server processes with [$GX]: $($H root@10.33.1.$DN "grep -a -l '${GX%%=*}' /proc/[0-9]*/environ 2>/dev/null | wc -l")"
  $H root@10.33.1.$CLI "touch $NS/router_tok.on"
  $H root@10.33.1.$CLI "bash $NS/agx_r2.sh $DN start 'http://10.33.1.$PN:30000 http://10.33.1.$PN:30300'" > $T/$RUN-$NAME.router.txt 2>&1
  W=""; [ $k = 1 ] && W="--warm"
  grep -q "tokenizer \[--tokenizer-path" $T/$RUN-$NAME.router.txt || { say "group $NAME: router came up WITHOUT the tokenizer ($(tail -n 1 $T/$RUN-$NAME.router.txt | cut -c1-160)): SKIPPED"; continue; }
  say "group $NAME: levels start (rates $RATES, $SECS s each, first level after the warm pass if any)"
  $H root@10.33.1.$CLI "docker exec toklin-cli python3 /work/stress/frontab.py http://127.0.0.1:29000 /work/out/cap/n2hf32 --out /work/out/fe/$RUN-$NAME.jsonl --tag $RUN-$NAME --rates $RATES --seconds $SECS --cap-out $CAPOUT --procs 6 --drain 300 --no-spec $W" > $T/$RUN-$NAME.frontab.txt 2>&1
  say "group $NAME: $(grep '^RESULT' $T/$RUN-$NAME.frontab.txt | python3 -c "
import sys, json
for l in sys.stdin:
    j = json.loads(l[l.index('{'):]); print('rate %s achieved %s ttft p90 %s chunks/s %s errors %s;' % (j.get('offered_rps'), j.get('achieved_rps'), j.get('ttft_p90'), j.get('chunks_per_s'), j.get('errors')), end=' ')" 2>&1 | cut -c1-400)"
done
bye
