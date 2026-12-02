#!/bin/bash
# SE（12-01 夜，总控 19:0x 排）：D 上共享专家改 FP8 的 D 单压（decode 的第 2 关）。083 单机 DEP8（树 sglang-pr-dtest，decode 12-01 晚给的），P 用 084。
# 做法照 D5：nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288，每卡 20 / 22 / 24，上下文 150,000，臂序 A B B A。
#   A = fx2d 的 D（宽块、fastids、FOLD、BV8，加 MegaMoE 两个变量），FP8 形状用 agx_d6.sh 默认的 4 个；B = A + FP8SHAPES 多两个共享专家的形状（4096x4096,4096x2048）。
#   形状用 agx_d6.sh 的 FP8SHAPES 变量传（decode：别放进 DXENV）。每臂核：D 进程环境里的 SGLANG_PREFILL_FP8_PROJ_SHAPES；日志里 Releasing the BF16 weights of shape (4096, 4096) / (4096, 2048)
#   B > 0、A = 0；DFLASH draft FP8 copies 的数 B 比 A 少 10；ValueError 两臂都 0。判据（decode 读）：三档平均每步快 >= 1 %，且大于两次 A 之差的 2 倍。
# ABBA 之后：084 的两个 PP4 起一次；D 按自然接受长度（nat）先起 A、再起 B（P 不重起），各回放两遍，次序 A A B B（specdec 判读；入口 SGS / SRARGS，标签 A = sf0a sf0b，B = sf1a sf1b）。
#   每次起机四遍，次序 a g h b：a、b 是原样回放（自然接受长度）；g、h 是温度 0、留文本的回放（总控 19:4x 加，specdec 的 sd_replay.py，同 ovl_check.sh 的 g、h；D 上唯一的输出质量证据）。
#   总控 20:0x 加精度评测：A 那次在 b 之后跑两遍（第二遍作噪声底），B 那次跑一遍；每遍 = MMLU 全量 + GSM8K，温度 0，经 079 的路由器走 P -> D。
#     入口由 e2e 备：EVALSH（默认 /root/toklin-glm53/tmp_e2e/se_eval.sh），调用 `bash EVALSH <标签> http://127.0.0.1:29000 <数据集目录> <输出目录>`，退出码 0 算跑完，最后一行是一行摘要；
#     数据集目录 EVALSETS（默认 /root/toklin-glm53/tmp_control/evalsets，总控下）。到评测那一步时入口或数据集不在，就跳过评测，不影响别的。标签 A = sf0e sf0f，B = sf1e。
#   时间不够从后往前砍，保 B 的 g、h 和 A、B 各一遍评测：按剩余分钟定（每遍评测按 EVMIN 分钟算，默认 20）：
#     A 的 b 剩不到 80 不跑；A 第一遍评测剩不到 70 不跑；A 第二遍评测剩不到 75 不跑；B 的 b 剩不到 28 不跑；B 的评测剩不到 EVMIN 不跑。
#   specdec 19:2x：入口用原 n2hf32（sg_screen83c.sh，--cap-out 1000），不用全冷；每遍跑 outcount_check.py，记 D 日志的 Traceback / AssertionError / retract 行数；每次起机记 BF16 换下的形状数（A 4、B 6）和 D 环境里 SGLANG_SIMULATE_ACC 变量数（应为 0）。
# 开始条件：本脚本起来以后 series.log 出现行首的 PFAB3 收尾行（"PFAB pfab3 done:"），且 pf_ab3.sh 不在跑；或者 stress/seab.go。最晚 LATEST（默认 12-02 01:30）。
#   然后：083 / 084 卡空（最多等 30 分钟，不杀），没有别人的容器（被别人占了就不起，不抢）；083 树上 n2_dsawide.py --check 是 patched。
# 停：stress/stop.seab；截止 DLMIN（默认 300）分钟；任何退出都停 083 / 084。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash se_ab.sh > /root/toklin-glm53/tmp_pd-sizing/se.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; HS="ssh -o BatchMode=yes -o ConnectTimeout=10"; TS=/root/toklin-glm53/tmp_specdec; W=/root/glm53-wideep
DN=${DN:-83}; PN=${PN:-84}; IPP=10.33.1.$PN; DTREE=${DTREE:-/work/n2/sglang-pr-dtest/python}; TREEH=/root/glm53-wideep/n2/sglang-pr-dtest; DLMIN=${DLMIN:-300}
EVALSH=${EVALSH:-/root/toklin-glm53/tmp_e2e/se_eval.sh}; EVALSETS=${EVALSETS:-/root/toklin-glm53/tmp_control/evalsets}; EVMIN=${EVMIN:-20}; EVMAX=${EVMAX:-40}
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"
SHB=24896x4096,4096x8192,4096x16384,16384x1536,4096x4096,4096x2048
SGS=${SGS:-sg_screen83c.sh}; SRARGS=${SRARGS:---cap-out 1000}
BASEX="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048"
PALL="SGLANG_X_KDA_FI_OUT_VIEW=1 SGLANG_X_KDA_FI_DIRECT=1 SGLANG_X_KDA_FI_PACK=1 SGLANG_X_KDA_FI_DESC_CACHE=1024"      # 回放时 P 照 fx2d：三项同开
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
say() { echo "SEAB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
phealth() { for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && return 0; sleep 10; done; return 1; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/seab.go
E=$(date -d "${LATEST:-2026-12-02 01:30}" +%s)
ready() { [ -f $S/seab.go ] && return 0
  ps -eo args | grep -q "[p]f_ab3.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^PFAB pfab3 done:"; }
say "armed: waits for PFAB3's end (its own end line at line start, no pf_ab3.sh running) or $S/seab.go, until $(date -d @$E '+%m-%d %H:%M'); then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels 20 22 24, ctx 150000; B adds FP8 shapes 4096x4096,4096x2048; then natural-acceptance replays A / B ($SGS)"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.seab ] && { say "stop.seab present while waiting: nothing started"; exit 1; }
  sleep 30
done
for i in $(seq 1 180); do
  busy=""; for n in $DN $PN; do v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || busy="$busy $n:${v:-?}MiB"; done
  [ -z "$busy" ] && break; [ $i = 1 ] && say "waiting: GPUs in use on [$busy] (not touching the containers)"; sleep 10
done
[ -z "$busy" ] || { say "GPUs still in use after 30 min [$busy]: STOPPED, nothing started"; exit 1; }
for n in $DN $PN; do
  o=$($H root@10.33.1.$n "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ -z "$o" ] || { say "node $n has other containers [$o]: STOPPED, nothing started"; exit 1; }
done
c=$($H root@10.33.1.$DN "python3 $NS/n2_dsawide.py $TREEH --check 2>&1 | tail -n 1")
say "dsawide check on $DN: [$c]"
case "$c" in *"'patched'"*) case "$c" in *base*|*other*) say "tree $TREEH not as decode said: STOPPED, nothing started"; exit 1;; esac;; *) say "tree $TREEH not as decode said: STOPPED, nothing started"; exit 1;; esac
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, deadline $(date -d @$DL +%T)"
cd $S; k=0
dcheck() {   # $1 = 标签，$2 = 臂名：起机后的生效证据（decode 给的）
  for g in node0; do
    lg=/root/glm53-wideep/logs/$1-d.$g.log
    say "arm $2: Releasing BF16 (4096, 4096) $($H root@10.33.1.$DN "grep -a -c 'Releasing the BF16 weights of shape (4096, 4096)' $lg"), (4096, 2048) $($H root@10.33.1.$DN "grep -a -c 'Releasing the BF16 weights of shape (4096, 2048)' $lg"); distinct BF16-released shapes $($H root@10.33.1.$DN "grep -a -o 'Releasing the BF16 weights of shape ([0-9, ]*)' $lg | sort -u | wc -l") (A 4, B 6); $($H root@10.33.1.$DN "grep -a -o 'DFLASH draft FP8 copies: [0-9]*' $lg | head -n 1"); ValueError lines $($H root@10.33.1.$DN "grep -a -c ValueError $lg")"
  done; }
envchk() {   # D 起好后读进程环境里的形状
  ( for i in $(seq 1 120); do grep -a -q "^AGXD $1-d .*READY" $L/series.log && break; sleep 15; done
    say "arm $2: decode process SGLANG_PREFILL_FP8_PROJ_SHAPES = [$($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep '^SGLANG_PREFILL_FP8_PROJ_SHAPES=' | cut -d= -f2")], SGLANG_SIMULATE_ACC variables $($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep -c '^SGLANG_SIMULATE_ACC'")" ) & }
for A in "A|" "B|$SHB" "B2|$SHB" "A2|"; do
  IFS='|' read -r NAME SH <<< "$A"; k=$((k + 1)); RUN=se-$k-$NAME
  [ -f $S/stop.seab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, FP8SHAPES [${SH:-default 4 shapes}]"
  envchk $RUN "$k $NAME"
  if [ -n "$SH" ]; then FP8SHAPES=$SH DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE" ./nsd_run.sh $RUN $PN dset_dep16_288.json "20 22 24" 150000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  else DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE" ./nsd_run.sh $RUN $PN dset_dep16_288.json "20 22 24" 150000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null; fi
  dcheck $RUN "$k $NAME"
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-600)"
done
say "ABBA arms done"
# 自然接受长度的回放（specdec 判读）：P（084 两个 PP4）起一次；D 先起 A 回放两遍，再只重起 D 为 B 回放两遍
PUP=0
for A in "A|sf0a sf0b|" "B|sf1a sf1b|$SHB"; do
  IFS='|' read -r NAME TAGS SH <<< "$A"; RUN=se-nat-$NAME
  [ -f $S/stop.seab ] && { say "stop file present before the natural replays $NAME"; break; }
  if [ $PUP = 0 ]; then for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done
  else $H root@10.33.1.$DN "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; fi
  sleep 20
  $H root@10.33.1.$DN "rm -f /root/glm53-wideep/dgk/build_root/*/lock"
  say "natural $NAME: boot D (nat, FP8SHAPES [${SH:-default}])$([ $PUP = 0 ] && echo " and P on $PN" || echo ", P on $PN kept running")"
  envchk $RUN "nat $NAME"
  if [ -n "$SH" ]; then FP8SHAPES=$SH DTREE=$DTREE XENV="$BASE" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
  else DTREE=$DTREE XENV="$BASE" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1; fi
  grep -a -q "^AGXD $RUN-d .*READY" $L/series.log || { say "natural $NAME: decode engine not ready: skipped"; continue; }
  dcheck $RUN "nat $NAME"
  if [ $PUP = 0 ]; then (L3=0 PTREE=/work/n2/sglang-pr-kdafi/python XENV="$BASEX $PALL" PXTRA="$PX" $S/agx_p3.sh $RUN-p$PN $PN 240 9000000 0.85 32 > $L/$RUN-p$PN.out 2>&1); fi
  phealth || { say "natural $NAME: P not healthy after 10 min: skipped"; continue; }
  PUP=1
  set -- $TAGS
  for tg in $1 ${1%a}g ${1%a}h $2; do
    case $tg in *b) left=$(( (DL - $(date +%s)) / 60 )); need=28; [ $NAME = A ] && need=80
      [ $left -lt $need ] && { say "natural $NAME: $tg skipped: $left min left before the deadline (need $need; the greedy passes and the evaluations come first)"; continue; };; esac
    rec=$W/logs/replay-$tg.jsonl; [ -f $rec ] && mv $rec $rec.old.$(date +%s)      # 回放脚本是追加写，先挪开同名旧记录
    case $tg in
      *a|*b)
        say "natural $NAME: $SGS $tg start"
        (cd $TS && BOOT=0 DTAG=$RUN-d PNS=$PN RARGS="$SRARGS" ./$SGS $tg ft-ctl-r8 6 n2hf32 32 > $T/se-sg-$tg.out 2>&1)
        say "natural $NAME: $tg done: $(grep -a "^SCREEN $tg acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-200)";;
      *)      # 温度 0、留文本（照 ovl_check.sh 的 g / h，客户端换成本机 079 的 toklin-cli；路由器是前一遍 a 起的）
        c=$(docker exec toklin-cli python3 -c "import socket; socket.create_connection(('127.0.0.1', 29000), 3); print('open')" 2>/dev/null)
        [ "$c" = open ] || { say "natural $NAME: $tg BLOCKED: no router on port 29000 in toklin-cli on 079"; continue; }
        AH=$(grep -m1 -o 'A="[^"]*"' $TS/$SGS | cut -d'"' -f2)      # 清 P 缓存的请求头从回放脚本里取，不写进这里
        F=""; for u in http://$IPP:30000 http://$IPP:30300; do F="$F $(curl -s -m 180 -o /dev/null -w '%{http_code}' -X POST -H "$AH" $u/flush_cache)"; done
        say "natural $NAME: $tg greedy pass (temperature 0, text kept) start, prefill caches flushed:$F"
        T0=$(date -u +%T)
        timeout 1500 docker exec -i toklin-cli python3 -u - http://127.0.0.1:29000 /work/out/cap/n2hf32 --out /work/logs/replay-$tg.jsonl --conc 32 --tag $tg --cap-out 1000 --temperature 0 --keep-text > $W/logs/replay-$tg.log 2>&1 < $TS/sd_replay.py
        T1=$(date -u +%T)
        say "natural $NAME: $tg done: $(tail -n 1 $W/logs/replay-$tg.log | cut -c1-200); acceptance node $DN ($T0-$T1 UTC): $($HS root@10.33.1.$DN "python3 - $W/logs/$RUN-d.node0.log --from=$T0 --to=$T1" < $S/n2_acc.py | tail -n 2 | tr '\n' ' ')";;
    esac
    oc=$(python3 $TS/outcount_check.py $rec --capdir=/data/glm53-wideep/out/cap/n2hf32 --cap=1000 2>&1); ocr=$?
    say "natural $NAME: $tg replay record $rec; $(echo "$oc" | grep -a '^OUTCOUNT' | tail -n 1 | cut -c1-200) (exit $ocr)"
    lg=$W/logs/$RUN-d.node0.log
    say "natural $NAME: after $tg, decode log so far: Traceback $($H root@10.33.1.$DN "grep -a -c Traceback $lg"), AssertionError $($H root@10.33.1.$DN "grep -a -c AssertionError $lg"), retract $($H root@10.33.1.$DN "grep -a -c -i retract $lg")"
  done
  # 精度评测（总控 20:0x）：A 两遍、B 一遍，入口 e2e 备；路由器是前面 a / b 那遍起的（079 本机网络，端口 29000）
  EVT="sf1e"; [ $NAME = A ] && EVT="sf0e sf0f"
  for et in $EVT; do
    left=$(( (DL - $(date +%s)) / 60 )); need=$EVMIN; case $et in sf0e) need=70;; sf0f) need=75;; esac
    [ $left -lt $need ] && { say "natural $NAME: evaluation $et skipped: $left min left before the deadline (need $need)"; continue; }
    [ -s $EVALSH ] || { say "natural $NAME: evaluation $et skipped: entry $EVALSH not there"; continue; }
    [ -n "$(ls -A $EVALSETS 2>/dev/null)" ] || { say "natural $NAME: evaluation $et skipped: no data sets in $EVALSETS"; continue; }
    curl -s -m 5 -o /dev/null http://127.0.0.1:29000/health || { say "natural $NAME: evaluation $et skipped: no router on 127.0.0.1:29000"; continue; }
    eo=/root/toklin-glm53/runs/se-eval/$et; mkdir -p $eo
    say "natural $NAME: evaluation $et start (entry $EVALSH md5 $(md5sum $EVALSH | cut -c1-12), data $EVALSETS, out $eo, at most $EVMAX min)"
    timeout $((EVMAX * 60)) bash $EVALSH $et http://127.0.0.1:29000 $EVALSETS $eo > $eo/eval.out 2>&1 < /dev/null; er=$?
    say "natural $NAME: evaluation $et done (exit $er): $(tail -n 1 $eo/eval.out | cut -c1-240)"
    say "natural $NAME: after $et, decode log so far: Traceback $($H root@10.33.1.$DN "grep -a -c Traceback $lg"), AssertionError $($H root@10.33.1.$DN "grep -a -c AssertionError $lg"), retract $($H root@10.33.1.$DN "grep -a -c -i retract $lg")"
  done
done
say "END: arms done, natural replays done"
exit 0
