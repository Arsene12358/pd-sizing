#!/bin/bash
# #4（2026-11-30 夜，总控压缩后的设计）：D 每步时间的开关对比，083 单机 DEP8（副本树 sglang-pr-dtest，补丁 18:46 已打），P 用 080，固定接受长度 4.2。
# 每次起机一臂，用 nsd_run.sh（decode 运行单第 2 节的命令）。总控 11-30 晚缩短：每卡只压 20 / 22 / 24，不要 16 和重复档；上下文目标 174,000。
# 臂的次序：A WK W K A（A = 全关；WK = 两个同开，决定名额的就是它，所以紧跟第一个 A；W = SGLANG_X_DSA_DEC_WIDE_BLOCK=1；K = SGLANG_X_KDA_VERIFY_PREP=1）。
# “P 在各臂之间不重启”没做：nsd_run.sh 每次自己起停 P 和 D，要改共用脚本，风险大。P 和 D 是并行起的，D 约 640 s，P 不占额外时间。
# 判据（decode / 总控）：每卡 20 / 22 / 24 下每步都变短，平均 ≥ 1 %，且大于两次 A 之差的 2 倍；WK 看两项能否相加（名额抬到 26 要合计省 ≥ 2.5 ms）。
# 等 #2 的 fe_ab.sh 结束才开始。在 079 上脱离运行：setsid nohup bash d4_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d4.out 2>&1 < /dev/null &
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8"
say() { echo "D4AB $* $(date +%T)" >> $L/series.log; }
cd $S
say "armed: waits for fe_ab.sh (#2) to end; arms A WK W K A on DEP8 83 (tree sglang-pr-dtest), P 80, acc 4.2, levels 20 22 24, no repeat"
for i in $(seq 1 1440); do ps -eo args | grep -q "[f]e_ab.sh" || break; sleep 10; done
k=0
for A in "A|" "WK|SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_KDA_VERIFY_PREP=1" "W|SGLANG_X_DSA_DEC_WIDE_BLOCK=1" "K|SGLANG_X_KDA_VERIFY_PREP=1" "A|"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=d4-$k-$NAME
  [ -f $S/stop.d4ab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, extra decode env [$X]"
  DN=83 N=8 BMAX=28 ACC=4.2 DTREE=/work/n2/sglang-pr-dtest/python DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE $X" \
    ./nsd_run.sh $RUN 80 dset_dep16_288.json "20 22 24" 174000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  # 开关是否生效：D 的启动参数 / 环境里有没有这个变量（引擎已停，只读日志）
  [ -n "$X" ] && say "arm $k $NAME: switch in the decode engine's recorded environment: $($H root@10.33.1.83 "grep -a -l '${X%%=*}' /root/glm53-wideep/logs/$RUN-d.node0.args /root/glm53-wideep/logs/$RUN-d*.args 2>/dev/null | wc -l") args files; AGXD6 line: $(grep "AGXD6 $RUN-d" $L/series.log | tail -n 1 | grep -o 'xenv \[.*' | cut -c1-200)"
  say "arm $k $NAME: steps: $(grep '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-600)"
done
say "end"
