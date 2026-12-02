#!/bin/bash
# kvoh4.sh = kvoh3.sh 改成 kvcache 的 kvevskip P 单压（总控 12-01 19:0x 排：接在 D6 之后，约 03:00–04:40，截止 06:00；kvcache/results/20261201-kvoh3/kvevskip_stress.md）：
#   080 两个 PP4（sglang-pr-kdafi）+ 082 DEP8，pset_pp4_fs440.json，在途 "20 20"，存储关；补丁 n2_kvevskip.py（md5 d008a7216e5d）所有臂都带，链开头打、任何退出都还原。
#   臂：off / ev（kvev.on + 订阅的 cache_aware 路由器）/ evskip（同 ev，加 SGLANG_X_KVEV_SKIP_TIER_MOVES=1）/ off2。剩下的时间不够 150 分钟就去掉 ev（kvcache：拿 kvoh3 的 ev 当对照）。
#   开事件的臂结束时存路由器 /metrics 里 sgl_router_kv_ 开头的全部行；最后照 kvoh3 跑驱逐探针，P 带同一个变量；探针跑完接 kvcache 的 ca_check_ss.sh
#   （md5 5006859ceee8，在 086 主机上跑，要路由器真转发，所以放在探针这一段；它失败不拦探针、不影响收尾）。
# 开始条件：本脚本起来以后 series.log 出现行首的 D6 收尾行（"D6AB END:" 或 "D6AB done:"），且 d6_ab.sh 不在跑；或者 stress/kvoh4.go。最晚 LATEST（默认 12-02 04:40）开始。
#   D6 数值核对判“带修复对不上”提前停时，它写的也是 "D6AB done:"，这条照样接着起（总控 19:0x）。
# 截止：开始后 DLMIN 分钟和 DEADLINE_AT（默认 12-02 06:00）里早的那个。停止文件 stress/stop.kvoh4。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash kvoh4.sh > /root/toklin-glm53/tmp_pd-sizing/kvoh4.out 2>&1 < /dev/null
set -u
RUN=${RUN:-kvoh4}
S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; W=/root/glm53-wideep
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"
PN=${PN:-80}; DN=${DN:-82}; CLI=86; IPP=10.33.1.$PN; IPC=10.33.1.$CLI; PU="http://$IPP:30000 http://$IPP:30300"; O=$T/$RUN; CO=/work/tmp_pd-sizing/$RUN
export PTREE=/work/n2/sglang-pr-kdafi/python; TREEH=$W/n2/sglang-pr-kdafi
BASEX="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048"
SCHED="--schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
DLMIN=${DLMIN:-180}
say() { echo "KVOH $* $(date +%T)" >> $L/series.log; }
fin() {      # 可以重复调用：每一步都是“停 / 删”，已经停了也没关系
  $H root@$IPC "bash $NS/kvoh_router.sh $DN stop x x" > /dev/null 2>&1
  $H root@$IPP "rm -f $NS/kvev.on" > /dev/null 2>&1
  if [ -f $O/.mc ]; then (cd $S && ./mc_up.sh stop "$PN") > $O/mc_stop.txt 2>&1; $H root@$IPP "rm -rf /data/toklin-mc/kvev" > /dev/null 2>&1; rm -f $O/.mc; mc="store stopped, /data/toklin-mc/kvev removed"; else mc="store not started"; fi
  for n in $PN $DN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done
  if [ -f $O/.kvevskip ]; then kv=$($H root@$IPP "python3 $NS/n2_kvevskip.py $TREEH --revert" 2>&1 | tail -n 1); case "$kv" in reverted*) rm -f $O/.kvevskip;; esac; kv="kvevskip patch revert: [$kv]"; else kv="kvevskip patch not ours, left as it was"; fi
  say "END: router stopped, kvev.on removed, $mc, nodes [$PN $DN] stopped, $kv, kvevskip --check now: $($H root@$IPP "python3 $NS/n2_kvevskip.py $TREEH --check 2>&1 | tail -n 1")"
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
cp -f /root/toklin-glm53/tmp_kvcache/n2_kvevskip.py $T/ 2>/dev/null
for f in n2_kvevskip.py evict_probe.py a2_client.py kvoh_router.sh; do [ -s $T/$f ] || { say "missing $T/$f: STOPPED, nothing started"; exit 1; }; done
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/kvoh4.go
E9=$(date -d "${LATEST:-2026-12-02 04:40}" +%s); EA=$(date -d "${DEADLINE_AT:-2026-12-02 06:00}" +%s)
ready() { [ -f $S/kvoh4.go ] && return 0
  ps -eo args | grep -q "[d]6_ab.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^D6AB END:\|^D6AB done:"; }
say "armed $RUN: waits for D6's end (its own end line at line start, no d6_ab.sh running) or $S/kvoh4.go, until $(date -d @$E9 '+%m-%d %H:%M'); then arms off ev evskip off2 on P $PN (D $DN, patch n2_kvevskip on all arms), then the evict probe and ca_check_ss; deadline min(start + $DLMIN min, $(date -d @$EA '+%m-%d %H:%M'))"
until ready; do
  [ $(date +%s) -gt $E9 ] && { say "D6 not ended and no go file by $(date -d @$E9 +%H:%M): STOPPED, nothing started"; exit 1; }
  [ -f $S/stop.kvoh4 ] && { say "stop file present while waiting: STOPPED, nothing started"; exit 1; }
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
DL=$(( $(date +%s) + DLMIN * 60 )); [ $DL -gt $EA ] && DL=$EA
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$PN $DN] free, deadline $(date -d @$DL +%T)"
for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done; sleep 20
$H root@$IPP "rm -f $NS/kvev.on"
scp -q -o BatchMode=yes $T/kvoh_router.sh root@$IPC:$NS/ || { say "router script not copied to $CLI: STOPPED"; exit 1; }
$H root@$IPC "docker start toklin-cli; touch $NS/router_tok.on" > /dev/null 2>&1
# 0 kvevskip 补丁（kvcache 的 n2_kvevskip.py，所有臂都带，只用环境变量切换）
m=$(md5sum $T/n2_kvevskip.py | cut -c1-12)
[ "$m" = d008a7216e5d ] || { say "n2_kvevskip.py md5 [$m], not d008a7216e5d: STOPPED"; exit 1; }
scp -q -o BatchMode=yes $T/n2_kvevskip.py root@$IPP:$NS/ && r=$($H root@$IPP "python3 $NS/n2_kvevskip.py $TREEH" 2>&1 | tail -n 1)
case "${r:-}" in patched*) touch $O/.kvevskip;; "already patched"*) ;; *) say "kvevskip patch on $TREEH not applied: [${r:-not run}]: STOPPED"; exit 1;; esac
say "kvevskip patch on $TREEH: [$r]"
# D：和 #1 的 pfab-d 一样
$H root@10.33.1.$DN "rm -f $W/dgk/build_root/*/lock"
XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
grep -a -q "^AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: STOPPED"; exit 1; }
# 一、四臂
PX="--enable-hierarchical-cache --hicache-size 150 $SCHED"
k=0
ARMS=${ARMS-off ev evskip off2}; [ $(( (DL - $(date +%s)) / 60 )) -lt 150 ] && { ARMS=$(echo " $ARMS " | sed 's/ ev / /; s/^ //; s/ $//'); say "less than 150 min left: ev arm dropped (kvcache: kvoh3's ev is the reference), arms [$ARMS]"; }
for A in "off|" "ev|" "evskip|SGLANG_X_KVEV_SKIP_TIER_MOVES=1" "off2|"; do
  IFS='|' read -r NAME AX <<< "$A"; k=$((k + 1)); EN=$RUN-$k-$NAME-p$PN
  [ -f $S/stop.kvoh4 ] && { say "stop file present before arm $k $NAME: STOPPED"; exit 1; }
  case " $ARMS " in *" $NAME "*) ;; *) say "arm $k $NAME: not in ARMS [${ARMS-}], skipped"; continue;; esac
  EV=0; case $NAME in ev*) EV=1;; esac
  if [ $EV = 1 ]; then $H root@$IPP "touch $NS/kvev.on"; else $H root@$IPP "rm -f $NS/kvev.on"; fi
  say "arm $k $NAME: boot P, extra env [$AX], kvev.on $( [ $EV = 1 ] && echo present || echo absent)"
  (L3=0 XENV="$BASEX $AX" PXTRA="$PX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
  phealth || { say "arm $k $NAME: P not healthy after 10 min: SKIPPED"; continue; }
  say "arm $k $NAME: kv-events-config in the args of a / b: $($H root@$IPP "grep -a -c 'kv-events-config' $W/logs/$EN-a.node0.args $W/logs/$EN-b.node0.args 2>/dev/null | cut -d: -f2 | tr '\n' ' '")"
  if [ $EV = 1 ]; then
    rtr start $RUN.router.$NAME && say "arm $NAME: router (cache_aware, subscribe only) up: $(tail -n 1 $O/$RUN.router.$NAME.start.txt | cut -c1-160)" \
      || say "arm $NAME: router not up as ordered ($(tail -n 1 $O/$RUN.router.$NAME.start.txt | cut -c1-160)); arm runs anyway, judge it without a subscriber"
  fi
  ATTACH=1 L3=0 EN=$EN DT=$RUN-d DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_df.pt" DUR=120 SKIP=15 TOL=-1 ./nsp_run2.sh $RUN-$k $PN pset_pp4_fs440.json "20 20" > $L/$RUN-$k.nsp.out 2>&1 < /dev/null
  say "arm $k $NAME: $(grep -a "^NSP $RUN-$k in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine: engine-log tok\/s \([0-9.]*\).*errors \([0-9]*\).*/\1:\2(err \3)/' | tr '\n' ' ') | per engine a / b: $(pereng $RUN-$k)"
  for g in a b; do say "arm $k $NAME engine $g log: $($H root@$IPP "grep -a -c 'Traceback\|RuntimeError' $W/logs/$EN-$g.node0.log") error lines, KVC miss lines $($H root@$IPP "grep -a -c 'KVC miss' $W/logs/$EN-$g.node0.log")"; done
  if [ $EV = 1 ]; then      # kvcache 要的：路由器 /metrics 里 sgl_router_kv_ 开头的全部行
    $H root@$IPC "curl -s -m 10 http://127.0.0.1:29000/metrics" | grep -E '^sgl_router_kv_' > $O/$RUN.router.$NAME.metrics.txt
    say "arm $NAME: router block_stored [$(grep '^sgl_router_kv_event_blocks_total' $O/$RUN.router.$NAME.metrics.txt | grep block_stored | tr '\n' ' ' | cut -c1-240)], batches lost [$(grep '^sgl_router_kv_event_batches_lost_total' $O/$RUN.router.$NAME.metrics.txt | awk '{s += $NF} END {print s + 0}')], metrics in $O/$RUN.router.$NAME.metrics.txt"
    rtr stop
  fi
done
# 二、驱逐续接探针
[ -f $S/stop.kvoh4 ] && { say "stop file present before the evict probe: STOPPED"; exit 1; }
$H root@$IPP "$NS/node2.sh stop" > /dev/null 2>&1; sleep 15
$H root@$IPP "touch $NS/kvev.on"
touch $O/.mc
(cd $S && ./mc_up.sh start "$PN" 64gb kvev 400000000000) > $O/mc_start.txt 2>&1
grep -q "READY master" $O/mc_start.txt || { say "evict: store not ready ($(tail -n 1 $O/mc_start.txt | cut -c1-200)): SKIPPED"; exit 1; }
EN=$RUN-evict-p$PN; ok=0
for HCS in 6 10; do      # kvcache：6 GB 起不来就用 10
  say "evict: boot P, L3=mc (master $IPP, tag kvev1, L3PT 8192), MTT 1000000, --hicache-size $HCS, delay 100000, SGLANG_X_KVEV_SKIP_TIER_MOVES=1, kvev.on"
  (L3=mc MCMASTER_IP=$IPP L3PT=8192 L3TAG=kvev1 XENV="$BASEX SGLANG_X_MAMBA_STORAGE_DELAY_TOKENS=100000 SGLANG_X_KVEV_SKIP_TIER_MOVES=1" \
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
# kvcache 的缓存感知检查（单压版，路由器在 086、真转发；第一次在真路由器上跑，失败不拦探针、不影响收尾）
CK=/root/toklin-glm53/tmp_kvcache/ca_check_ss.sh
if [ "$(md5sum $CK 2>/dev/null | cut -c1-12)" = 5006859ceee8 ] && scp -q -o BatchMode=yes $CK root@$IPC:$W/tmp_pd-sizing/$RUN/; then
  $H root@$IPC "bash $W/tmp_pd-sizing/$RUN/ca_check_ss.sh $RUN '$PU' $W/tmp_pd-sizing/$RUN" > $O/cachk.txt 2>&1; rc=$?
  say "ca_check exit $rc: $(tail -n 2 $O/cachk.txt | cut -c1-240 | tr '\n' ' ')"
  for f in cachk.jsonl cachk.client.txt cachk.metrics.before.txt cachk.metrics.after.txt; do scp -q -o BatchMode=yes root@$IPC:$W/tmp_pd-sizing/$RUN/$f $O/ 2>/dev/null; done
else say "ca_check not run: $CK missing, md5 not 5006859ceee8, or not copied to $CLI"; fi
$H root@$IPC "curl -s -m 10 http://127.0.0.1:29000/metrics" | grep -E '^sgl_router_kv_' > $O/router.kv.after_cachk.txt 2>/dev/null
say "evict: files in 079:$O (evict.txt / evict.jsonl, router and P metrics before / after, P log lines, store metrics, router log, cachk.*)"
exit 0
