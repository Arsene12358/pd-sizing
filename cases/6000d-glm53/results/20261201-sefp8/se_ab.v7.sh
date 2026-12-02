#!/bin/bash
# SE（12-01 夜，总控 19:0x 排）：D 上共享专家改 FP8 的 D 单压（decode 的第 2 关）。083 单机 DEP8（树 sglang-pr-dtest，decode 12-01 晚给的），P 用 084。
# 做法照 D5：nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288，每卡 20 / 22 / 24，上下文 150,000，臂序 A B B A。
#   A = fx2d 的 D（宽块、fastids、FOLD、BV8，加 MegaMoE 两个变量），FP8 形状用 agx_d6.sh 默认的 4 个；B = A + FP8SHAPES 多两个共享专家的形状（4096x4096,4096x2048）。
#   形状用 agx_d6.sh 的 FP8SHAPES 变量传（decode：别放进 DXENV）。每臂核：D 进程环境里的 SGLANG_PREFILL_FP8_PROJ_SHAPES；日志里 Releasing the BF16 weights of shape (4096, 4096) / (4096, 2048)
#   B > 0、A = 0；DFLASH draft FP8 copies 的数 B 比 A 少 10；ValueError 两臂都 0。判据（decode 读）：三档平均每步快 >= 1 %，且大于两次 A 之差的 2 倍。
# ABBA 之后：084 的两个 PP4 起一次；D 按自然接受长度（nat）先起 A、再起 B（P 不重起），各回放两遍，次序 A A B B（specdec 判读；入口 SGS / SRARGS，标签 A = sf0a sf0b，B = sf1a sf1b）。
#   每次起机的次序：a → g h → b → 精度评测（A 两遍、B 一遍）→ logprobs 两遍 l m。
#     总控 20:1x 定的是 logprobs 在评测之前；带 logprobs 没人试过、可能把引擎弄挂，A 的评测是 B 的对照，所以挪到最后（19:0x 报总控）。
#     a、b：原样回放（自然接受长度），sg_screen83c.sh。g、h：温度 0、留文本，specdec 的 greedy_pass.sh（CN=79 DNODES=83 PFX=sf，K = 0 / 1）。
#     l、m：同一个 greedy_pass.sh，PASSES="l m" REPLAY=sd_replay_lp.py XARGS="--logprobs 5"（specdec 20:3x）；失败记一行往下走，另记这两遍期间 D 日志新增的 Traceback / AssertionError。
#     精度评测：每遍 MMLU 全量 5-shot + GSM8K test，温度 0，/v1/completions，经 079 的路由器走 P -> D。e2e 的 acc_eval.sh（e2e/v7/acc/README.md）：
#       `bash /root/toklin-glm53/stress/acc_eval.sh <RUN> <A1|A2|B> http://127.0.0.1:29000 32`，RUN = ACCRUN（默认 se1201）；先 5 题试探，答不上或没数据就 BLOCKED、退出 1，链往下走。
#       输出 /root/glm53-wideep/out/acc/<RUN>-<标签>.{mmlu,gsm8k}.jsonl；对比用 acc_cmp.py，判读交 specdec。每遍最多 EVMAX（40）分钟。
#   时间不够的砍法（总控 20:1x）：先砍 b，再砍评测的第二遍（A2）；g、h、logprobs、A1 和 B 尽量保住。按剩余分钟定：
#     A 的 b 剩不到 95 不跑；A1 剩不到 70、A2 剩不到 95 不跑；B 的 b 剩不到 35 不跑；B 的评测剩不到 25 不跑；g、h 和 l、m 不按时间砍。
#   specdec 19:2x：入口用原 n2hf32（sg_screen83c.sh，--cap-out 1000），不用全冷；每遍跑 outcount_check.py，记 D 日志的 Traceback / AssertionError / retract 行数；每次起机记 BF16 换下的形状数（A 4、B 6）和 D 环境里 SGLANG_SIMULATE_ACC 变量数（应为 0）。
# 开始条件：本脚本起来以后 series.log 出现行首的 PFAB3 收尾行（"PFAB pfab3 done:"），且 pf_ab3.sh 不在跑；或者 stress/seab.go。最晚 LATEST（默认 12-02 01:30）。
#   然后：083 / 084 卡空（最多等 30 分钟，不杀），没有别人的容器（被别人占了就不起，不抢）；083 树上 n2_dsawide.py --check 是 patched。
# 停：stress/stop.seab；截止 DLMIN（默认 300）分钟；任何退出都停 083 / 084。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash se_ab.sh > /root/toklin-glm53/tmp_pd-sizing/se.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; HS="ssh -o BatchMode=yes -o ConnectTimeout=10"; TS=/root/toklin-glm53/tmp_specdec; W=/root/glm53-wideep
DN=${DN:-83}; PN=${PN:-84}; IPP=10.33.1.$PN; DTREE=${DTREE:-/work/n2/sglang-pr-dtest/python}; TREEH=/root/glm53-wideep/n2/sglang-pr-dtest; DLMIN=${DLMIN:-300}
LPMAX=${LPMAX:-25}; ACCSH=${ACCSH:-/root/toklin-glm53/stress/acc_eval.sh}; ACCRUN=${ACCRUN:-se1201}; EVMIN=${EVMIN:-20}; EVMAX=${EVMAX:-40}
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
# 自然接受长度的回放（specdec 判读）：P（084 两个 PP4）起一次；D 先起 A、再只重起 D 为 B；每次起机 a → g h → b → 评测 → logprobs 两遍
left() { echo $(( (DL - $(date +%s)) / 60 )); }
errs() { say "natural $NAME: after $1, decode log so far: Traceback $($H root@10.33.1.$DN "grep -a -c Traceback $lg"), AssertionError $($H root@10.33.1.$DN "grep -a -c AssertionError $lg"), retract $($H root@10.33.1.$DN "grep -a -c -i retract $lg")"; }
occk() { local rec=$W/logs/replay-$1.jsonl oc ocr; oc=$(python3 $TS/outcount_check.py $rec --capdir=/data/glm53-wideep/out/cap/n2hf32 --cap=1000 2>&1); ocr=$?
  say "natural $NAME: $1 replay record $rec; $(echo "$oc" | grep -a '^OUTCOUNT' | tail -n 1 | cut -c1-200) (exit $ocr)"; }
natp() {   # 原样回放一遍（自然接受长度），$1 = 标签
  local rec=$W/logs/replay-$1.jsonl; [ -f $rec ] && mv $rec $rec.old.$(date +%s)      # 回放脚本是追加写，先挪开同名旧记录
  say "natural $NAME: $SGS $1 start"
  (cd $TS && BOOT=0 DTAG=$RUN-d PNS=$PN RARGS="$SRARGS" ./$SGS $1 ft-ctl-r8 6 n2hf32 32 > $T/se-sg-$1.out 2>&1)
  say "natural $NAME: $1 done: $(grep -a "^SCREEN $1 acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-200)"; occk $1; errs $1; }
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
  PUP=1; K=0; [ $NAME = B ] && K=1; lg=$W/logs/$RUN-d.node0.log; set -- $TAGS
  natp $1 a
  # 温度 0、留文本两遍：specdec 的 greedy_pass.sh（客户端 079，用前一遍留下的路由器，每遍清 P 缓存，自己删旧记录）
  say "natural $NAME: greedy passes sf${K}g sf${K}h start (greedy_pass.sh md5 $(md5sum $TS/greedy_pass.sh 2>/dev/null | cut -c1-12))"
  (cd $TS && CN=79 DNODES=$DN PFX=sf timeout 1800 bash greedy_pass.sh $K $RUN-d $PN > $T/se-gp-$K.out 2>&1 < /dev/null); gr=$?
  say "natural $NAME: greedy passes done (exit $gr): $(grep -a '^SCREEN' $T/se-gp-$K.out | tail -n 1 | cut -c1-200)"
  for tg in sf${K}g sf${K}h; do occk $tg; done; errs "sf${K}g / sf${K}h"
  need=35; [ $NAME = A ] && need=95
  if [ $(left) -lt $need ]; then say "natural $NAME: $2 skipped: $(left) min left before the deadline (need $need; greedy, one evaluation per arm and logprobs come first)"; else natp $2 b; fi
  # 精度评测（总控 20:0x 要，e2e 20:0x 交）：e2e 的 acc_eval.sh，A 两遍（A1、A2）、B 一遍（B），RUN 三遍相同；路由器是前面那几遍起的（079 本机网络，端口 29000）
  #   它先发 5 题试探，答不上写 ACCEVAL … BLOCKED、退出 1；没有数据也是 BLOCKED。series.log 里每个评测它自己写一行 ACCEVAL。
  EVT="B"; [ $NAME = A ] && EVT="A1 A2"
  for et in $EVT; do
    need=25; case $et in A1) need=70;; A2) need=95;; esac
    [ $(left) -lt $need ] && { say "natural $NAME: evaluation $ACCRUN $et skipped: $(left) min left before the deadline (need $need)"; continue; }
    [ -s $ACCSH ] || { say "natural $NAME: evaluation $ACCRUN $et skipped: entry $ACCSH not there"; continue; }
    curl -s -m 5 -o /dev/null http://127.0.0.1:29000/health || { say "natural $NAME: evaluation $ACCRUN $et skipped: no router on 127.0.0.1:29000"; continue; }
    say "natural $NAME: evaluation $ACCRUN $et start (acc_eval.sh md5 $(md5sum $ACCSH | cut -c1-12), at most $EVMAX min)"
    timeout $((EVMAX * 60)) bash $ACCSH $ACCRUN $et http://127.0.0.1:29000 32 > $T/se-acc-$et.out 2>&1 < /dev/null; er=$?
    say "natural $NAME: evaluation $ACCRUN $et done (exit $er): $(grep -a "^ACCEVAL $ACCRUN $et " $L/series.log | tail -n 2 | cut -c1-160 | tr '\n' ';')"; errs "evaluation $et"
  done
  # 带 logprobs 的两遍 l、m（总控 20:1x 要，specdec 20:3x 给命令）：温度 0、--logprobs 5，greedy_pass.sh 换回放脚本。
  # 引擎在 DFLASH + fastids 下带 logprobs 没人试过，可能把引擎弄挂，所以放在这次起机的最后（评测之后），失败记一行往下走。
  tb=$($H root@10.33.1.$DN "grep -a -c Traceback $lg"); ab=$($H root@10.33.1.$DN "grep -a -c AssertionError $lg")
  say "natural $NAME: logprob passes sf${K}l sf${K}m start (greedy_pass.sh md5 $(md5sum $TS/greedy_pass.sh | cut -c1-12), sd_replay_lp.py md5 $(md5sum $TS/sd_replay_lp.py 2>/dev/null | cut -c1-12), at most $LPMAX min)"
  (cd $TS && CN=79 DNODES=$DN PFX=sf PASSES="l m" REPLAY=sd_replay_lp.py XARGS="--logprobs 5" timeout $((LPMAX * 60)) bash greedy_pass.sh $K $RUN-d $PN > $T/se-lp-$K.out 2>&1 < /dev/null); lr=$?
  say "natural $NAME: logprob passes done (exit $lr): $(grep -a 'merged .* records' $T/se-lp-$K.out | sed 's/ [0-9:]*$//' | tr '\n' ';' | cut -c1-260) $(grep -a '^SCREEN' $T/se-lp-$K.out | tail -n 1 | cut -c1-120)"
  say "natural $NAME: during the logprob passes the decode log gained Traceback $(( $($H root@10.33.1.$DN "grep -a -c Traceback $lg") - tb )), AssertionError $(( $($H root@10.33.1.$DN "grep -a -c AssertionError $lg") - ab ))"
done
say "END: arms done, natural replays done"
exit 0
