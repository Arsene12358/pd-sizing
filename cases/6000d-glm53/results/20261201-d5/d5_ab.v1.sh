#!/bin/bash
# D5（12-01，总控 16:0x 排）：D 每步时间，基线 对 “K + kernels 的四个小开关全开”（补丁 n2_dsmall.py，decode 接进 082 的副本树）。
# 做法照 #4（d4_ab.sh）：082 单机 DEP8，P 用 080，nsd_run.sh，BMAX 28，固定接受长度 4.2，每卡 20 / 22 / 24，上下文 174,000；臂序 A B B A，每臂一次起机。
# 基线 = fx2d 的 D（W、fastids 开）；两臂都在打了补丁的副本树上（开关不设时走原代码）。判据（总控）：三档平均每步快 >= 1 %，且大于两次 A 之差的 2 倍。
# 开始条件：本脚本起来以后 series.log 出现行首的 "KVOH END:"（kvoh3 收尾行）且没有 kvoh3.sh 在跑；或者 stress/d5ab.go。最晚 LATEST（默认 12-02 08:00）。
#   然后：082 / 080 卡空（最多等 30 分钟，不杀），没有别人的容器；082 上补丁 --check 是 patched（DCHECK 给命令），不是就不起。
# 停：stress/stop.d5ab（下一臂之前停）；截止：开始后 DLMIN（默认 180）分钟，看门狗停整个进程组；任何退出都停 082 / 080。
# 在 079 上脱离运行（必须 setsid）：DTREE=... DCHECK='...' setsid -f nohup bash d5_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d5.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
DN=${DN:-82}; PN=${PN:-80}; DTREE=${DTREE:?DTREE = decode 的副本树（容器路径，到 python 为止）}; DCHECK=${DCHECK:?DCHECK = 在 $DN 宿主机上核对补丁的命令}
DLMIN=${DLMIN:-180}
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"
BX=${BX:-SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1}
say() { echo "D5AB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/d5ab.go
E=$(date -d "${LATEST:-2026-12-02 08:00}" +%s)
ready() { [ -f $S/d5ab.go ] && return 0
  ps -eo args | grep -q "[k]voh3.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^KVOH END:"; }
say "armed: waits for kvoh3's end line (KVOH END at line start, no kvoh3.sh running) or $S/d5ab.go, until $(date -d @$E '+%m-%d %H:%M'); then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels 20 22 24; B adds [$BX]"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.d5ab ] && { say "stop.d5ab present while waiting: nothing started"; exit 1; }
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
c=$($H root@10.33.1.$DN "$DCHECK" 2>&1 | tail -n 1)
say "patch check on $DN: [$c]"
case "$c" in *patched*) case "$c" in *base*|*other*) say "patch check not all patched: STOPPED, nothing started"; exit 1;; esac;; *) say "patch check not patched: STOPPED, nothing started"; exit 1;; esac
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, deadline $(date -d @$DL +%T)"
cd $S; k=0
for A in "A|" "B|$BX" "B2|$BX" "A2|"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=d5-$k-$NAME
  [ -f $S/stop.d5ab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, extra decode env [$X]"
  DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE $X" \
    ./nsd_run.sh $RUN $PN dset_dep16_288.json "20 22 24" 174000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  say "arm $k $NAME: switches in the decode args: $($H root@10.33.1.$DN "for v in $(for x in $BASE $X; do echo -n "${x%%=*} "; done); do grep -a -o \"\$v=[^ ]*\" /root/glm53-wideep/logs/$RUN-d.node0.args 2>/dev/null | tail -n 1; done | tr '\n' ' '")"
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-600)"
done
say "END: arms done"
exit 0
