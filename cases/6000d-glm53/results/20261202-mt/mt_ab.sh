#!/bin/bash
# MT（12-02 清早，总控 20:5x 排）：D 每步时间，A = D5 的 B 臂（K + 四个小开关）对 B = A + kernels 的合并 MoE token 次序补丁（dg_megatile.py --rr，decode 接在 082 的 dgk/root_rr）。
# 做法照 D5：082 单机 DEP8，P 用 080，nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288，每卡 20 / 22 / 24，上下文 150,000；臂序 A B B A，每臂一次起机。树两臂都是 sglang-pr-dsm。
#   A：DXENV = fx2d 的 D + 四个小开关和 K（= D5 的 B），合并 MoE 用默认 root（不设 ROOT）和 build_root。
#   B：同 A，但 DG_SM120_MEGA_MOE_BUILD_DIR 换成 /work/dgk/build_rr（替换，不是两个都写；B 编出来的东西不能落进 build_root），再加 SGLANG_SM120_FP4_MEGA_MOE_ROOT=/work/dgk/root_rr。
#   起机等就绪放宽到 READY=1800 秒（第一次 B 要现编内核；decode 20:5x：A 也可能碰上草稿输出头预编译慢）。
# 每臂核（decode 20:5x 给的）：
#   起前：082 上 dg_megatile.py --check：root_rr 是 "check patched f311c3c3fed2"、root 是 "check base 047bb9dcd0e9"，不对就停。
#   起后：/proc/<pid>/environ 里 ROOT 和 BUILD_DIR 的取值（B：/work/dgk/root_rr、/work/dgk/build_rr；A：不设 ROOT、build_root），不对就跑完这臂后停；B 臂后 build_rr 不为空。
#   跑后：D 日志（去掉 server_args 那行）有 Traceback / illegal memory access / unspecified launch failure / CUDA error / timed out / watchdog / “SM120 FP4 MegaMoE kernel error word” 任何一个就停，记那行（kernels 在 019 上原版和补丁都有约五分之一崩或超时）。
#   每臂记每步和接受长度（steps.log 的 STEPS 行）。判据（decode 读）：三档平均每步快 >= 1 %，且大于两次 A 之差的 2 倍。
# 开始条件（总控 20:4x 改）：stress/mt.go（总控 touch，kernels 第二遍干净才放），且 D6 链做完前两段后让出 082 / 080（touch tmp_pd-sizing/d6.yield_mt），且 kvoh4.sh 不在跑。
#   mt.go 到 GIVEUP（默认 12-02 06:00）还没有就放弃；最晚 LATEST（默认 12-02 06:00）开始。
#   D6 让出后先等今晚起不起 fx3 的决定（总控 22:0x）：fx3.go 或 mt.go 被删 = 不跑；fx3.no = 马上开始；最多等 DECMIN（30）分钟。
#   然后：082 / 080 卡空（最多等 30 分钟，不杀），没有别人的容器。
# 停：stress/stop.mtab（下一臂之前停）；截止：开始后 DLMIN（默认 150）分钟和 DEADLINE_AT（默认 12-02 08:00）里早的那个；任何退出都停 082 / 080。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash mt_ab.sh > /root/toklin-glm53/tmp_pd-sizing/mt.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
DN=${DN:-82}; PN=${PN:-80}; DTREE=${DTREE:-/work/n2/sglang-pr-dsm/python}; DLMIN=${DLMIN:-150}
MEGA="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable"
REST="SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1 SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1"
AENV="$MEGA DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root $REST"
BENV="$MEGA SGLANG_SM120_FP4_MEGA_MOE_ROOT=/work/dgk/root_rr DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_rr $REST"
ERRS="Traceback|illegal memory access|unspecified launch failure|CUDA error|timed out|watchdog|SM120 FP4 MegaMoE kernel error word"      # 最后一项 decode 20:5x 加（kernels）：合并 MoE 封装的守护线程打的，某次等待 30 s 超时、那一步输出没写
say() { echo "MTAB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
MAIN=$$
EG=$(date -d "${GIVEUP:-2026-12-02 06:00}" +%s); E=$(date -d "${LATEST:-2026-12-02 06:00}" +%s); EA=$(date -d "${DEADLINE_AT:-2026-12-02 08:00}" +%s)
ready() { [ -f $S/mt.go ] && [ -f $T/d6.yield_mt ] || return 1
  ps -eo args | grep -q "[k]voh4.sh" && return 1; return 0; }
say "armed: waits for $S/mt.go (control; given up if it is not there by $(date -d @$EG '+%m-%d %H:%M')) and for the D6 chain to hand over 082 / 080 ($T/d6.yield_mt, after its parts 1 and 2), no kvoh4.sh, until $(date -d @$E '+%m-%d %H:%M'); then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels 20 22 24, ctx 150000; B = A with the merged-MoE root root_rr and build dir build_rr"
until ready; do
  [ ! -f $S/mt.go ] && [ $(date +%s) -gt $EG ] && { say "no $S/mt.go by $(date -d @$EG '+%m-%d %H:%M'): given up, nothing started"; exit 1; }
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.mtab ] && { say "stop.mtab present while waiting: nothing started"; exit 1; }
  sleep 30
done
# 总控 22:0x：D6 第 2 段出数后要先定今晚起不起 fx3。D6 让出两台以后，先等这个决定，最多 DECMIN（默认 30）分钟：
#   stress/fx3.go 出现、或 mt.go 被删 = 起 fx3，MT 不跑；stress/fx3.no 出现 = 不起，马上开始；到时没有消息也开始。
DW=$(( $(date +%s) + ${DECMIN:-30} * 60 )); say "082 / 080 handed over by D6: waiting up to ${DECMIN:-30} min for the fx3 decision ($S/fx3.go or $S/fx3.no)"
while [ $(date +%s) -lt $DW ]; do
  [ -f $S/fx3.go ] && { say "fx3.go: MT not run, nothing started"; exit 1; }
  [ -f $S/mt.go ] || { say "mt.go removed: MT not run, nothing started"; exit 1; }
  [ -f $S/stop.mtab ] && { say "stop.mtab present: nothing started"; exit 1; }
  [ -f $S/fx3.no ] && { say "fx3.no: going on"; break; }
  sleep 20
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
dgchk() { c1=$($H root@10.33.1.$DN "python3 /root/toklin-glm53/tmp_decode/dg_megatile.py /root/glm53-wideep/dgk/root_rr --check 2>&1 | tail -n 1")
  c2=$($H root@10.33.1.$DN "python3 /root/toklin-glm53/tmp_decode/dg_megatile.py /root/glm53-wideep/dgk/root --check 2>&1 | tail -n 1")
  [ "$c1" = "check patched f311c3c3fed2" ] && [ "$c2" = "check base 047bb9dcd0e9" ]; }
dgchk || { say "merged-MoE roots on $DN not as decode said: root_rr [$c1] root [$c2]: STOPPED, nothing started"; exit 1; }
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 )); [ $DL -gt $EA ] && DL=$EA
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, root_rr [$c1] root [$c2], deadline $(date -d @$DL +%T)"
cd $S; k=0
for A in "A|$AENV" "B|$BENV" "B2|$BENV" "A2|$AENV"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=mt-$k-$NAME; rm -f $T/mt.bad
  [ -f $S/stop.mtab ] && { say "stop file present before arm $k $NAME"; break; }
  dgchk || { say "arm $k $NAME: merged-MoE roots changed: root_rr [$c1] root [$c2]: STOPPED"; break; }
  case $NAME in B*) WANT="/work/dgk/root_rr /work/dgk/build_rr";; *) WANT="unset /work/dgk/build_root";; esac
  say "arm $k $NAME: start, decode env [$X]"
  ( for i in $(seq 1 160); do grep -a -q "^AGXD $RUN-d .*READY" $L/series.log && break; sleep 15; done      # D 起好后读进程环境
    got=$($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && e=\$(tr '\\0' '\\n' < /proc/\$p/environ) && echo \"\$(echo \"\$e\" | grep '^SGLANG_SM120_FP4_MEGA_MOE_ROOT=' | cut -d= -f2 | grep . || echo unset) \$(echo \"\$e\" | grep '^DG_SM120_MEGA_MOE_BUILD_DIR=' | cut -d= -f2 | grep . || echo unset)\"")
    if [ "$got" = "$WANT" ]; then say "arm $k $NAME: decode process environ ROOT / BUILD_DIR = [$got] as wanted"
    else say "arm $k $NAME: decode process environ ROOT / BUILD_DIR = [$got], wanted [$WANT]: NOT VALID, the chain stops after this arm"; touch $T/mt.bad; fi ) & EP=$!
  RD=1800
  DN=$DN N=8 BMAX=28 ACC=4.2 READY=$RD DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$X" \
    ./nsd_run.sh $RUN $PN dset_dep16_288.json "20 22 24" 150000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  kill $EP 2>/dev/null; wait $EP 2>/dev/null      # 只等环境核对那个子进程（看门狗也是子进程，不能整体 wait）
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-600)"
  say "arm $k $NAME: step ms at full occupancy: $(bash $T/d5_steps.sh $RUN 2>/dev/null | sed 's/^[^ ]* //' | tr '\n' ';')"
  case $NAME in B*) say "arm $k $NAME: build_rr entries $($H root@10.33.1.$DN "ls /root/glm53-wideep/dgk/build_rr | wc -l") (must not be 0)";; esac
  bad=$($H root@10.33.1.$DN "cat /root/glm53-wideep/logs/$RUN-d.node*.log 2>/dev/null | grep -a -v 'server_args=' | grep -a -E '$ERRS' | head -n 3 | cut -c1-200")
  say "arm $k $NAME: 'SM120 FP4 MegaMoE kernel error word' lines in the decode logs: $($H root@10.33.1.$DN "cat /root/glm53-wideep/logs/$RUN-d.node*.log 2>/dev/null | grep -a -c 'SM120 FP4 MegaMoE kernel error word'") (must be 0)"
  [ -n "$bad" ] && { say "arm $k $NAME: decode log has [$(echo "$bad" | tr '\n' '|')]: STOPPED"; break; }
  [ -f $T/mt.bad ] && { say "arm $k $NAME: environ not as wanted: STOPPED"; break; }
done
say "END: arms done"
exit 0
