#!/bin/bash
# kvoh3.sh = kvoh2.sh 挪到 fx2b 之后（总控 12-01 08:4x，第 3 项）：085 让给 kimi，P 改在 080（PN，默认 80），D 仍是 082，路由器和探针仍在 086；
#   存储（Mooncake）跟着 P 在 080 上（PD 集群内）。开始条件改成 "P16 $AFTER done"（AFTER 默认 fx2c；exit 0 或它的 aiperf 汇总在），最晚 LATEST（date -d 认的写法，默认 17:00）；
#   收尾加一步：未命中日志补丁是本链打上的，就在节点停了以后还原（080 的树 fx2b 和以后的端到端都要用）。截止默认 200 分钟。
#   和第 1、2 项（084 + 083，回放在 079）同时跑：机器不重叠；那边回放时的 n2_cap.sh 会让这边的 nsp_run2.sh 等着，只会晚，不会撞。
# kvoh2.sh = kvoh.sh 加 ARMS（要跑的开销臂，默认 "off miss ev off2"；ARMS="" 只跑探针）。11-30 23:2x 总控：fx2 今晚跑，kvoh 四臂已跑完，探针挪到 fx2 之后。
# 原说明：12-01 早上（fx2 之后）的一条链。总控 11-30 21:0x 排，kvcache 定的参数（pd-sizing/STATUS.md 第 7 节）：
#   一、两项开销的 P 单压，tck 的做法（nsp_run2.sh ATTACH=1，pset_pp4_fs440.json，在途 "20 20"，DUR 120，TOL=-1 不提前停）。
#      085 两个 PP4（树 sglang-pr-kdafi，不带存储，基础环境和 #1 的 off 一样），082 单机 DEP8 只起一次（照 #1 的 pfab-d：自然接受长度，BMAX 28）。
#      臂：off → miss（SGLANG_X_KVC_MISS_LOG=1）→ ev（kvev.on，086 上一个 cache_aware 路由器订阅两台 P 的事件，不转发；请求照 tck 直接打到 P）
#      → off2（第二次起机，和 off 的差 = 同一设置两次起机之差）。线：每引擎每秒现算，开和关相差 <= 1 %，同一引擎跨臂比。
#   二、kvcache 的驱逐续接探针（evict_probe.py）：085 上起 Mooncake（mc_up.sh，只用 085，上限 4e11），P 重起（L3=mc，查找阈值 8192，
#      显存池 MTT 1,000,000，主机层 --hicache-size 6，延迟写 100000，未命中日志开，kvev.on），086 的路由器 cache_aware 真转发，探针最多 30 分钟。
#      --fill-total = max(8,000,000, 2 x (显存池 + 主机层 + 1,000,000))，按起机后 /metrics 读到的值算。
#   收尾（trap，加看门狗）：停路由器，删 kvev.on，mc_up.sh stop "85" 并删 085 的 /data/toklin-mc/kvev，停 085 和 082。
# 开始条件：本脚本起来以后 series.log 出现 "P16 fx2 done"（fx2 的收尾行，失败时也写），p16.sh 已不在跑，并且 fx2 确实跑完了窗口
#   （aiperf 汇总 runs/fx2*/client/agentx/fx2*/profile_export_aiperf.json 已在）或者已过 04:00（总控 21:2x：fx2 起机阶段失败时，04:00 前机器留给 e2e 重跑）；
#   或者 stress/kvoh.go 存在（总控手动放行）。最多等到 09:00，等不到就什么都不动。然后 082 / 085 卡空（最多再等 30 分钟，不杀别人的东西）。
# 截止：开始后 160 分钟（约 05:00 -> 07:40），到点看门狗停掉整个进程组再收尾。停止文件 stress/stop.kvoh：等待时、每臂前、探针前看到就停（占着节点时照常收尾）。
# 079 上要有：$T/n2_kvcmiss.py、$T/evict_probe.py、$T/a2_client.py（kvcache 的两份，md5 89e58e94 / afc78a81）、$T/kvoh_router.sh。
# 在 079 上脱离运行（必须 setsid：看门狗按进程组停）：setsid nohup bash kvoh3.sh > /root/toklin-glm53/tmp_pd-sizing/kvoh3.out 2>&1 < /dev/null &
set -u
RUN=${RUN:-kvoh3}
S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; W=/root/glm53-wideep
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"
PN=${PN:-80}; DN=${DN:-82}; CLI=86; IPP=10.33.1.$PN; IPC=10.33.1.$CLI; PU="http://$IPP:30000 http://$IPP:30300"; O=$T/$RUN; CO=/work/tmp_pd-sizing/$RUN
export PTREE=/work/n2/sglang-pr-kdafi/python; TREEH=$W/n2/sglang-pr-kdafi
BASEX="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048"
SCHED="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
DLMIN=${DLMIN:-200}
say() { echo "KVOH $* $(date +%T)" >> $L/series.log; }
fin() {      # 可以重复调用：每一步都是“停 / 删”，已经停了也没关系
  $H root@$IPC "bash $NS/kvoh_router.sh $DN stop x x" > /dev/null 2>&1
  $H root@$IPP "rm -f $NS/kvev.on" > /dev/null 2>&1
  if [ -f $O/.mc ]; then (cd $S && ./mc_up.sh stop "$PN") > $O/mc_stop.txt 2>&1; $H root@$IPP "rm -rf /data/toklin-mc/kvev" > /dev/null 2>&1; rm -f $O/.mc; mc="store stopped, /data/toklin-mc/kvev removed"; else mc="store not started"; fi
  for n in $PN $DN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done
  if [ -f $O/.kvcmiss ]; then kv=$($H root@$IPP "python3 $NS/n2_kvcmiss.py $TREEH --revert" 2>&1 | tail -n 1); case "$kv" in reverted*) rm -f $O/.kvcmiss;; esac; kv="kvcmiss patch revert: [$kv]"; else kv="kvcmiss patch not ours, left as it was"; fi
  say "END: router stopped, kvev.on removed, $mc, nodes [$PN $DN] stopped, $kv, radix file now $($H root@$IPP "md5sum $TREEH/python/sglang/srt/mem_cache/unified_radix_cache.py | cut -c1-12")"
}
phealth() {
  for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && return 0; sleep 10; done
  return 1
}
rtr() {      # $1 = start | stop，$2 = 日志名
  if [ $1 = stop ]; then $H root@$IPC "bash $NS/kvoh_router.sh $DN stop x x" > /dev/null 2>&1; return 0; fi
  $H root@$IPC "LOGN=$2 bash $NS/kvoh_router.sh $DN start cache_aware '$PU'" > $O/$2.start.txt 2>&1
  grep -q "tokenizer \[--tokenizer-path" $O/$2.start.txt && grep -q "readyz 200" $O/$2.start.txt || return 1
  for i in $(seq 1 12); do      # 两台 P 各一行 "kv-events: subscribing"，起来后最多再等 60 s
    [ "$($H root@$IPC "docker exec toklin-cli grep -c 'kv-events: subscribing' /work/logs/$2.log" 2>/dev/null)" -ge 2 ] 2>/dev/null && return 0; sleep 5
  done
  return 1
}
pmet() {     # 两台 P 的几个计数（引擎 a 在前）
  for p in 30000 30300; do curl -s -m 10 http://$IPP:$p/metrics | grep -E '^sglang:(prompt_tokens_total|uncached_prompt_tokens_histogram_(sum|count)|num_requests_total|max_total_num_tokens|hicache_host_total_tokens)' | grep -v 'pp_rank="[123]"' | sed "s/^/$p /"; done
}
pereng() {   # nsp_run2 的 RESULT 行里每个引擎的 engine_uncached_tok_s
  grep -h '^RESULT {"tag": "pp4-f' /root/toklin-glm53/runs/$1/p$PN/sweep.log 2>/dev/null | python3 -c "
import sys, json
for l in sys.stdin:
    j = json.loads(l[l.index('{'):]); print('%s: %s' % (j['tag'], ' / '.join('%.1f' % e['engine_uncached_tok_s'] for e in j['per_engine'])), end='; ')"
}
cd $S; mkdir -p $O
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid: the deadline stops this whole process group"; exit 2; }
for f in n2_kvcmiss.py evict_probe.py a2_client.py kvoh_router.sh; do [ -s $T/$f ] || { say "missing $T/$f: STOPPED, nothing started"; exit 1; }; done
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/kvoh.go
AFTER=${AFTER:-fx2c}; E9=$(date -d "${LATEST:-17:00}" +%s); [ $E9 -lt $(date +%s) ] && E9=$((E9 + 86400))
# 总控 11-30 21:2x 加的保险：p16.sh 失败时也写 "done"，fx2 在起机阶段失败的话 e2e 要能重跑。所以除了 "done" 行、p16.sh 已不在跑，
# 还要 fx2 确实跑完了窗口（aiperf 汇总已拷回 runs/fx2*/client/agentx/fx2*/，fx1 的在 fx1a/），或者已过 04:00。
# 12-01 改：端到端失败时不自动起（机器可能要留给 e2e 重跑），由总控 touch stress/kvoh.go 放行。
ready() { [ -f $S/kvoh.go ] && return 0
  d=$(tail -n +$((N0 + 1)) $L/series.log | grep -a "^P16 $AFTER[a-z0-9]* done" | tail -n 1); [ -n "$d" ] || return 1
  ps -eo args | grep -q "[p]16.sh" && return 1
  case "$d" in *"done (exit 0)"*) return 0;; esac
  ls /root/toklin-glm53/runs/$AFTER*/client/agentx/*/profile_export_aiperf.json > /dev/null 2>&1; }
say "armed $RUN (ARMS [${ARMS-off miss ev off2}]): waits for 'P16 $AFTER done' with exit 0 or $AFTER's aiperf summary, no p16.sh running, or $S/kvoh.go (until $(date -d @$E9 '+%m-%d %H:%M')); then arms off miss ev off2 on P $PN (D $DN), then the evict probe; deadline $DLMIN min after the start"
until ready; do
  [ $(date +%s) -gt $E9 ] && { say "no 'P16 $AFTER done' and no go file by $(date -d @$E9 +%H:%M): STOPPED, nothing started"; exit 1; }
  [ -f $S/stop.kvoh ] && { say "stop file present while waiting: STOPPED, nothing started"; exit 1; }
  sleep 30
done
# 先只读看卡空不空（照 pf_ab.sh）：不空就等，最多 30 分钟，不杀
for i in $(seq 1 180); do
  busy=""; for n in $DN $PN; do v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || busy="$busy $n:${v:-?}MiB"; done
  [ -z "$busy" ] && break; [ $i = 1 ] && say "waiting: GPUs in use on [$busy] (not touching the containers)"; sleep 10
done
[ -z "$busy" ] || { say "GPUs still in use after 30 min [$busy]: STOPPED, nothing started"; exit 1; }
for n in $DN $PN; do
  o=$($H root@10.33.1.$n "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ -z "$o" ] || { say "node $n has other containers [$o]: STOPPED, nothing started"; exit 1; }
done
# 从这里起占着节点：任何退出都收尾；看门狗到点停整个进程组（它自己不响应 TERM），再收尾
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$PN $DN] free, deadline $(date -d @$DL +%T)"
for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done; sleep 20
$H root@$IPP "rm -f $NS/kvev.on"
scp -q -o BatchMode=yes $T/kvoh_router.sh root@$IPC:$NS/ || { say "router script not copied to $CLI: STOPPED"; exit 1; }
$H root@$IPC "docker start toklin-cli; touch $NS/router_tok.on" > /dev/null 2>&1
# 0 未命中日志补丁（今晚 A2 打过就是 "already patched"；没打过就照 A2 的做法打；拒绝就不跑 miss 臂，探针也就看不到 "KVC miss" 行）
scp -q -o BatchMode=yes $T/n2_kvcmiss.py root@$IPP:$NS/ && r=$($H root@$IPP "python3 $NS/n2_kvcmiss.py $TREEH" 2>&1 | tail -n 1)
MISS=0; case "${r:-}" in patched*|"already patched"*) MISS=1;; esac; case "${r:-}" in patched*) touch $O/.kvcmiss;; esac
say "kvcmiss patch on $TREEH: ${r:-not run} (miss arm $( [ $MISS = 1 ] && echo on || echo SKIPPED))"
# D：和 #1 的 pfab-d 一样
$H root@10.33.1.$DN "rm -f $W/dgk/build_root/*/lock"
XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
grep -a -q "^AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: STOPPED"; exit 1; }
# 一、四臂
PX="--enable-hierarchical-cache --hicache-size 150 $SCHED"
k=0
for A in "off|" "miss|SGLANG_X_KVC_MISS_LOG=1" "ev|" "off2|"; do
  IFS='|' read -r NAME AX <<< "$A"; k=$((k + 1)); EN=$RUN-$k-$NAME-p$PN
  [ -f $S/stop.kvoh ] && { say "stop file present before arm $k $NAME: STOPPED"; exit 1; }
  case " ${ARMS-off miss ev off2} " in *" $NAME "*) ;; *) say "arm $k $NAME: not in ARMS [${ARMS-}], skipped"; continue;; esac
  [ $NAME = miss ] && [ $MISS = 0 ] && { say "arm $k miss: SKIPPED (patch not on the tree)"; continue; }
  if [ $NAME = ev ]; then $H root@$IPP "touch $NS/kvev.on"; else $H root@$IPP "rm -f $NS/kvev.on"; fi
  say "arm $k $NAME: boot P, extra env [$AX], kvev.on $( [ $NAME = ev ] && echo present || echo absent)"
  (L3=0 XENV="$BASEX $AX" PXTRA="$PX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
  phealth || { say "arm $k $NAME: P not healthy after 10 min: SKIPPED"; continue; }
  say "arm $k $NAME: kv-events-config in the args of a / b: $($H root@$IPP "grep -a -c 'kv-events-config' $W/logs/$EN-a.node0.args $W/logs/$EN-b.node0.args 2>/dev/null | cut -d: -f2 | tr '\n' ' '")"
  if [ $NAME = ev ]; then
    rtr start $RUN.router.ev && say "arm ev: router (cache_aware, subscribe only) up: $(tail -n 1 $O/$RUN.router.ev.start.txt | cut -c1-160)" \
      || say "arm ev: router not up as ordered ($(tail -n 1 $O/$RUN.router.ev.start.txt | cut -c1-160)); arm runs anyway, judge it without a subscriber"
  fi
  ATTACH=1 L3=0 EN=$EN DT=$RUN-d DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_df.pt" DUR=120 SKIP=15 TOL=-1 ./nsp_run2.sh $RUN-$k $PN pset_pp4_fs440.json "20 20" > $L/$RUN-$k.nsp.out 2>&1 < /dev/null
  say "arm $k $NAME: $(grep -a "^NSP $RUN-$k in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine: engine-log tok\/s \([0-9.]*\).*errors \([0-9]*\).*/\1:\2(err \3)/' | tr '\n' ' ') | per engine a / b: $(pereng $RUN-$k)"
  for g in a b; do say "arm $k $NAME engine $g log: $($H root@$IPP "grep -a -c 'Traceback\|RuntimeError' $W/logs/$EN-$g.node0.log") error lines, KVC miss lines $($H root@$IPP "grep -a -c 'KVC miss' $W/logs/$EN-$g.node0.log")"; done
  if [ $NAME = ev ]; then
    $H root@$IPC "curl -s -m 10 http://127.0.0.1:29000/metrics" | grep -E '^sgl_router_(kv_|cache_aware)' > $O/$RUN.router.ev.metrics.txt
    say "arm ev: router kv_events_total [$(grep '^sgl_router_kv_events_total' $O/$RUN.router.ev.metrics.txt | sed 's/^sgl_router_kv_events_total//' | tr '\n' ' ' | cut -c1-200)], batches lost [$(grep '^sgl_router_kv_event_batches_lost_total' $O/$RUN.router.ev.metrics.txt | awk '{s += $NF} END {print s + 0}')]"
    rtr stop
  fi
done
# 二、驱逐续接探针
[ -f $S/stop.kvoh ] && { say "stop file present before the evict probe: STOPPED"; exit 1; }
$H root@$IPP "$NS/node2.sh stop" > /dev/null 2>&1; sleep 15
$H root@$IPP "touch $NS/kvev.on"
touch $O/.mc
(cd $S && ./mc_up.sh start "$PN" 64gb kvev 400000000000) > $O/mc_start.txt 2>&1
grep -q "READY master" $O/mc_start.txt || { say "evict: store not ready ($(tail -n 1 $O/mc_start.txt | cut -c1-200)): SKIPPED"; exit 1; }
EN=$RUN-evict-p$PN; ok=0
for HCS in 6 10; do      # kvcache：6 GB 起不来就用 10
  say "evict: boot P, L3=mc (master $IPP, tag kvev1, L3PT 8192), MTT 1000000, --hicache-size $HCS, delay 100000, miss log on, kvev.on"
  (L3=mc MCMASTER_IP=$IPP L3PT=8192 L3TAG=kvev1 XENV="$BASEX SGLANG_X_MAMBA_STORAGE_DELAY_TOKENS=100000 SGLANG_X_KVC_MISS_LOG=1" \
    PXTRA="--enable-hierarchical-cache --hicache-size $HCS --hicache-storage-prefetch-retry-poll-interval 0 $SCHED" $S/agx_p3.sh $EN $PN 240 1000000 0.85 32 > $L/$EN.out 2>&1)
  phealth && { ok=1; break; }
  say "evict: P not healthy with --hicache-size $HCS"
done
[ $ok = 1 ] || { say "evict: P not healthy: SKIPPED"; exit 1; }
pmet > $O/p.metrics.boot.txt
DEV=$(grep 'max_total_num_tokens' $O/p.metrics.boot.txt | awk '{print $NF}' | python3 -c "import sys; print(int(max([float(x) for x in sys.stdin] or [0])))")
HOST=$(grep 'hicache_host_total_tokens' $O/p.metrics.boot.txt | awk '{print $NF}' | python3 -c "import sys; print(int(max([float(x) for x in sys.stdin] or [0])))")
FILL=$(python3 -c "import math; d, h = ${DEV:-0}, ${HOST:-0}; print(12000000 if d == 0 or h == 0 else max(8000000, int(math.ceil(2 * (d + h + 1000000) / 1e6)) * 1000000))")      # 读不到大小就按 12M 灌
say "evict: P sizes per engine: KV pool $DEV tokens, host tier $HOST tokens (sync lines a / b: $($H root@$IPP "for g in a b; do grep -a -o 'Sync fixed-size HiCache host token capacity from [0-9]* to [0-9]*' $W/logs/$EN-\$g.node0.log | tail -n 1 | awk '{print \$NF}'; done | tr '\n' ' '")); fill-total $FILL"
rtr start $RUN.router.evict || { say "evict: router not up as ordered ($(tail -n 1 $O/$RUN.router.evict.start.txt | cut -c1-160)): SKIPPED"; exit 1; }
$H root@$IPC "mkdir -p $W/tmp_pd-sizing/$RUN" && scp -q -o BatchMode=yes $T/evict_probe.py $T/a2_client.py root@$IPC:$W/tmp_pd-sizing/$RUN/ || { say "evict: probe not copied to $CLI: SKIPPED"; exit 1; }
$H root@$IPC "curl -s -m 10 http://127.0.0.1:29000/metrics" | grep -E '^sgl_router_(kv_|cache_aware)' > $O/router.metrics.before.txt; pmet > $O/p.metrics.before.txt
say "evict: probe start (30 min cap)"
$H root@$IPC "docker exec -w $CO toklin-cli timeout 1800 python3 $CO/evict_probe.py --url http://127.0.0.1:29000 --p http://$IPP:30000,http://$IPP:30300 --out $CO/evict.jsonl --fill-tokens 100000 --fill-parallel 4 --fill-total $FILL" > $O/evict.txt 2>&1; rc=$?
$H root@$IPC "curl -s -m 10 http://127.0.0.1:29000/metrics" | grep -E '^sgl_router_(kv_|cache_aware)' > $O/router.metrics.after.txt; pmet > $O/p.metrics.after.txt
[ $rc = 2 ] && for p in 30000 30300; do curl -s -m 10 http://$IPP:$p/metrics > $O/p$p.metrics.full.txt; done
say "evict: probe exit $rc: $(grep -E 'PASS|FAIL|INCONCLUSIVE|停' $O/evict.txt | tail -n 2 | tr '\n' ' ' | cut -c1-240)"
scp -q -o BatchMode=yes root@$IPC:$W/tmp_pd-sizing/$RUN/evict.jsonl $O/ 2>/dev/null
$H root@$IPC "docker exec toklin-cli cat /work/logs/$RUN.router.evict.log" > $O/$RUN.router.evict.log 2>&1
for g in a b; do $H root@$IPP "grep -a -E 'HiCache prefetch|KVC miss|delayed state writes' $W/logs/$EN-$g.node0.log" > $O/p$g.evict.lines.txt 2>&1; done
(cd $S && ./mc_up.sh metrics "$PN") > $O/mc_metrics.txt 2>&1
say "evict: files in 079:$O (evict.txt / evict.jsonl, router and P metrics before / after, P log lines, store metrics, router log)"
exit 0
