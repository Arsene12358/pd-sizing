#!/bin/bash
# 夜里第 1 项挪到 fx2 之后（总控 11-30 23:2x）：三项同开 对 三项同开 + dr2（ABBA），接 specdec 的 dr2 接受长度复核（sb0a sb2a sb2b sb0b），
# P = 084 两个 PP4（树 sglang-pr-kdafi），D = 083 单机 DEP8（自然接受长度），pf_ab2.sh，做完拆栈。和 pfab2_go.sh 只差开始条件：
# 本脚本起来以后 series.log 出现 "P16 fx2… done"，此刻没有 p16.sh 在跑，并且 fx2 的 aiperf 汇总（runs/fx2*/client/agentx/fx2*/profile_export_aiperf.json）
# 已在或者已过 04:00（fx2 起机阶段失败时，04:00 前机器留给 e2e 重跑）；或者 stress/pfab2.go。最多等到 09:00。
# 在 079 上脱离运行：setsid nohup bash pfab2_go2.sh > /root/toklin-glm53/tmp_pd-sizing/pfab2_go2.out 2>&1 < /dev/null &
L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; S=/root/toklin-glm53/stress
say() { echo "PFAB2 $* $(date +%T)" >> $L/series.log; }
N0=$(wc -l < $L/series.log); rm -f $S/pfab2.go
T4=$(date -d 04:00 +%s); [ $T4 -lt $(date +%s) ] && T4=$((T4 + 86400))
E9=$(date -d 09:00 +%s); [ $E9 -lt $(date +%s) ] && E9=$((E9 + 86400))
ready() { [ -f $S/pfab2.go ] && return 0
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^P16 fx2[a-z0-9]* done" || return 1
  ps -eo args | grep -q "[p]16.sh" && return 1
  ls /root/toklin-glm53/runs/fx2*/client/agentx/fx2*/profile_export_aiperf.json > /dev/null 2>&1 || [ $(date +%s) -ge $T4 ]; }
say "armed (after fx2): waits for 'P16 fx2 done', no p16.sh, and fx2's aiperf summary or past $(date -d @$T4 '+%m-%d %H:%M') (or $S/pfab2.go); then pf_ab2.sh pfab2 on P 84 + D 83: arms all adr adr2 all2, then specdec's dr2 replays sb0a sb2a sb2b sb0b"
until ready; do
  [ $(date +%s) -gt $E9 ] && { say "not started by 09:00: nothing started"; exit 1; }
  [ -f $S/stop.pfab ] && { say "stop.pfab present while waiting: nothing started"; exit 1; }
  sleep 30
done
say "go: starting pf_ab2.sh pfab2"
cd $S && PN=84 DN=83 PTREE=/work/n2/sglang-pr-kdafi/python SPEC_ARMS=$T/spec_arms2.txt SGS=sg_screen83c.sh SRARGS="--cap-out 1000 --bust --sessions 16 --turns 6" SPEC_KEEP=0 exec bash $T/pf_ab2.sh pfab2 $T/arms2.txt
