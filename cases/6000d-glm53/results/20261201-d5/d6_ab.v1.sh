#!/bin/bash
# D6（12-01 晚，总控 16:4x 排）：D 每步时间，RDMA 后端的 overlap（主机提前准备下一步）放开前后。接在 D5 之后，082 单机 DEP8 + P 080。
# 先数值核对（decode 的脚本 NUMCHECK，开 / 关各一遍，判据 decode 和 specdec 事先写下），最后一行含 PASS 才做单压；否则停。
# 单压照 D5：nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288，每卡 20 / 22 / 24 / 25 / 26，上下文 174,000，臂序 A B B A。
#   A = AX（默认 = D5 的 B 臂：fx2d 的 D + K + 小开关；和 decode 定），B = A + OVX（overlap 的开关，decode 给）。
# 开始条件：本脚本起来以后 series.log 出现行首的 D5 收尾行（"D5AB END:" 或 "D5AB done:"）且 d5_ab.sh 不在跑；或者 stress/d6ab.go。最晚 LATEST。
#   然后：082 / 080 卡空（最多等 30 分钟），没有别人的容器；补丁核对 PCHECK（decode 给的命令，在 082 宿主机上跑，输出含 FAIL / base / other 就不起）。
# 停：stress/stop.d6ab；截止 DLMIN（默认 240）分钟；任何退出都停 082 / 080。
# 在 079 上脱离运行（必须 setsid）：DTREE=... AX=... OVX=... PCHECK='...' NUMCHECK='...' setsid -f nohup bash d6_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d6.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
DN=${DN:-82}; PN=${PN:-80}; DLMIN=${DLMIN:-240}
DTREE=${DTREE:?DTREE}; OVX=${OVX:?OVX = overlap 开关}; PCHECK=${PCHECK:?PCHECK}; NUMCHECK=${NUMCHECK:?NUMCHECK}
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"
AX=${AX:-SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1}
say() { echo "D6AB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/d6ab.go
E=$(date -d "${LATEST:-2026-12-02 08:00}" +%s)
ready() { [ -f $S/d6ab.go ] && return 0
  ps -eo args | grep -q "[d]5_ab.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^D5AB END:\|^D5AB done:"; }
say "armed: waits for D5's end (its own end line at line start, no d5_ab.sh running) or $S/d6ab.go, until $(date -d @$E '+%m-%d %H:%M'); then the numeric check, then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels ${DLEVS:-20 22 24 25 26}; B adds [$OVX]"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.d6ab ] && { say "stop.d6ab present while waiting: nothing started"; exit 1; }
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
c=$($H root@10.33.1.$DN "$PCHECK" 2>&1 | tr '\n' ' ' | cut -c1-400)
say "patch check on $DN: [$c]"
case "$c" in *FAIL*|*base*|*other*|*REFUSED*|"") say "patch check not passed: STOPPED, nothing started"; exit 1;; esac
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, deadline $(date -d @$DL +%T); numeric check first"
cd $S
nc=$(bash -c "$NUMCHECK" 2>&1 | tail -n 1 | cut -c1-300)
say "numeric check: [$nc]"
case "$nc" in *PASS*) ;; *) say "numeric check did not pass: no stress arms"; exit 1;; esac
k=0
for A in "A|$AX" "B|$AX $OVX" "B2|$AX $OVX" "A2|$AX"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=d6-$k-$NAME
  [ -f $S/stop.d6ab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, extra decode env [$X]"
  DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE $X" \
    ./nsd_run.sh $RUN $PN dset_dep16_288.json "${DLEVS:-20 22 24 25 26}" 174000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  say "arm $k $NAME: switches in the decode args: $($H root@10.33.1.$DN "for v in $(for x in $BASE $X; do echo -n "${x%%=*} "; done); do grep -a -o \"\$v=[^ ]*\" /root/glm53-wideep/logs/$RUN-d.node0.args 2>/dev/null | tail -n 1; done | tr '\n' ' '")"
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-700)"
done
say "END: arms done"
exit 0
