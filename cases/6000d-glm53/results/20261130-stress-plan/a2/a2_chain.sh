#!/bin/bash
# 今晚 #1 和 specdec 回放之后的一条链（2026-11-30 夜，总控定：085 的 P + 082 的 D（#1 那台 pfab-d，不重启）+ 086 的路由器，不用存储）：
#   0. 等 pf_ab.sh 结束（它在 specdec 回放后留着栈），再等 go 文件（specdec 读完数后，或到截止时刻我手动 touch）；
#   1. prefill 的剖析（不计分）：P 带 OBS，在途 “20 20”，PROFK=2 PROFSTEPS=32；trace 留在 085 /root/glm53-wideep/prof/<RUN>/；
#   2. 085 上给 P 的树打 kvcache 的 n2_kvcmiss.py（默认关）；
#   3. A2：session_aware 一组（P 不带 KV 事件）→ 重启 P → cache_aware 8,192 一组（P 带 KV 事件：085 上 touch kvev.on）；kvcache 的 a2_client.py / a2_judge.py；
#   4. kvcmiss 的开销：P 单压（nsp_run2.sh ATTACH=1，pset_pp4_fs440.json，在途 “20 20”，DUR 120），SGLANG_X_KVC_MISS_LOG 关 / 开各一次起机；
#   5. 删 kvev.on，停 085 和 082。
# 在 079 上脱离运行：setsid nohup bash a2_chain.sh > /root/toklin-glm53/tmp_pd-sizing/a2.out 2>&1 < /dev/null &
set -u
S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; W=/root/glm53-wideep
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"
PN=${PN:-85}; DN=${DN:-82}; DT=${DT:-pfab-d}; CLI=86; IPP=10.33.1.$PN; PU="http://10.33.1.$PN:30000 http://10.33.1.$PN:30300"
export PTREE=${PTREE:-/work/n2/sglang-pr-kdafi/python}; TREEH=$W/n2/sglang-pr-kdafi
OBS="SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 SGLANG_LOG_FORWARD_ITERS=1 SGLANG_X_KDA_FI_PROBE=1"
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
say() { echo "A2N $* $(date +%T)" >> $L/series.log; }
boot_p() {   # $1 = 引擎标签，$2 = 额外环境，$3 = 1 时带 KV 事件
  if [ "${3:-0}" = 1 ]; then $H root@$IPP "touch $NS/kvev.on"; else $H root@$IPP "rm -f $NS/kvev.on"; fi
  say "boot P $1 kvev=${3:-0} env [${2:-}]"
  (L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048 ${2:-}" PXTRA="$PX" $S/agx_p3.sh $1 $PN 240 9000000 0.85 32 > $L/$1.out 2>&1)
  for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && return 0; sleep 10; done
  say "P $1 not healthy after 10 min"; return 1
}
cd $S
# 0
for i in $(seq 1 720); do ps -eo args | grep -q "[p]f_ab.sh" || break; sleep 10; done
say "armed: waiting for $T/a2.go (specdec done, or its deadline)"
for i in $(seq 1 720); do [ -f $T/a2.go ] && break; sleep 10; done
[ -f $T/a2.go ] || { say "no go file after 2 h: STOPPED"; exit 1; }
[ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://10.33.1.$DN:30000/health)" = 200 ] || { say "decode $DT on $DN not healthy: STOPPED"; exit 1; }
# 1 prefill 的剖析
if [ "${PROF:-1}" = 1 ]; then
  boot_p pfprof-p$PN "$OBS" 0 && { U0=$(date -u +%T)
    ATTACH=1 L3=0 EN=pfprof-p$PN DT=$DT DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" PROFK=2 PROFSTEPS=32 DUR=120 SKIP=15 ./nsp_run2.sh pfprof $PN pset_pp4_fs440.json "20 20" > $L/pfprof.nsp.out 2>&1 < /dev/null
    say "prefill profile pfprof: window UTC $U0 - $(date -u +%T); level times in runs/pfprof/p$PN/sweep.log; trace in $PN:$W/prof/pfprof/ (level 2 is the captured one, not scored)"; }
fi
# 2 kvcmiss 补丁（P 停着时打）
$H root@$IPP "$NS/node2.sh stop" > /dev/null 2>&1; sleep 15
scp -q -o BatchMode=yes $T/n2_kvcmiss.py root@$IPP:$NS/ && r=$($H root@$IPP "python3 $NS/n2_kvcmiss.py $TREEH" 2>&1 | tail -n 1)
say "kvcmiss patch on $TREEH: ${r:-not run}"
case "${r:-}" in patched*|"already patched"*) ;; *) say "kvcmiss patch not applied (REFUSED or not run): STOPPED before A2; nodes $PN $DN left as they are"; exit 1;; esac
# 3 A2 两组
group() {    # $1 = 策略
  $H root@10.33.1.$CLI "bash $NS/a2_router.sh $DN start $1 '$PU'" > $T/a2.router.$1.txt 2>&1
  grep -q "tokenizer \[--tokenizer-path" $T/a2.router.$1.txt || { say "group $1: router without the tokenizer: SKIPPED"; return; }
  $H root@10.33.1.$CLI "curl -s http://127.0.0.1:29000/metrics" > $T/a2.metrics.$1.before.txt
  $H root@10.33.1.$CLI "docker exec toklin-cli python3 /work/tmp_pd-sizing/a2_client.py --url http://127.0.0.1:29000 --trees 2 --dup 0 --stagger 2.5 --salt trial-$1 --out /work/tmp_pd-sizing/a2.$1.trial.jsonl" > $T/a2.$1.trial.txt 2>&1
  say "group $1 trial: $(tail -n 2 $T/a2.$1.trial.txt | tr '\n' ' ' | cut -c1-200)"
  $H root@10.33.1.$CLI "docker exec toklin-cli python3 /work/tmp_pd-sizing/a2_client.py --url http://127.0.0.1:29000 --stagger 2.5 --out /work/tmp_pd-sizing/a2.$1.jsonl" > $T/a2.$1.client.txt 2>&1
  $H root@10.33.1.$CLI "curl -s http://127.0.0.1:29000/metrics" > $T/a2.metrics.$1.after.txt
  $H root@10.33.1.$CLI "docker exec toklin-cli ps -o rss= -C sgl-router" > $T/a2.router_rss.$1.txt 2>&1
  say "group $1 router log: kv-events subscribing $($H root@10.33.1.$CLI "docker exec toklin-cli grep -c 'kv-events: subscribing' /work/logs/a2.router.$1.log"), not publishing $($H root@10.33.1.$CLI "docker exec toklin-cli grep -c 'worker is not publishing' /work/logs/a2.router.$1.log")"
  for g in a b; do $H root@$IPP "grep -a -c 'Prefill batch' $W/logs/a2$1-p$PN-$g.node0.log; grep -a -c 'KVC miss' $W/logs/a2$1-p$PN-$g.node0.log" > $T/a2.$1.p$g.counts.txt 2>&1; done
  $H root@10.33.1.$CLI "bash $NS/a2_router.sh $DN stop x x"
  say "group $1 done"
}
boot_p a2session_aware-p$PN "SGLANG_X_KVC_MISS_LOG=1" 0 && group session_aware
boot_p a2cache_aware-p$PN "SGLANG_X_KVC_MISS_LOG=1" 1 && group cache_aware
$H root@10.33.1.$CLI "docker exec toklin-cli python3 /work/tmp_pd-sizing/a2_judge.py /work/tmp_pd-sizing/a2.session_aware.jsonl /work/tmp_pd-sizing/a2.cache_aware.jsonl" > $T/a2.judge.txt 2>&1
say "judge: $(tail -n 3 $T/a2.judge.txt | tr '\n' ' ' | cut -c1-240)"
# 4 kvcmiss / KV 事件的开销那几遍：总控 11-30 20:2x 裁定今晚不跑（fx2 不带缓存感知路由，留给下一轮），A2 两组跑完就收。
# 5
$H root@$IPP "rm -f $NS/kvev.on"; say "kvev.on removed on $PN"
for n in $PN $DN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done
say "end: nodes [$PN $DN] stopped (A2 two groups only; the overhead runs were dropped by control)"
