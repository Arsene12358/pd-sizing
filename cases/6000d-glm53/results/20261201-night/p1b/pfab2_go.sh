#!/bin/bash
# 夜里第 1 项的起跑器（总控 11-30 22:1x 排）：三项同开 对 三项同开 + dr2，ABBA（all adr adr2 all2），P = 084 两个 PP4（树 sglang-pr-kdafi，
# 和 085 那棵改动文件相同），D = 083 单机 DEP8（默认解码树，自然接受长度，和 #1 的 pfab-d 一样），压法和 #1 完全一样（pf_ab.sh，LEV 默认 12 20）。
# 四臂之后接 specdec 的 dr2 接受长度复核（spec_arms2.txt：全关 -> dr2 -> dr2 -> 全关，sg_screen83c.sh，079 本机当客户端，回放参数 --cap-out 1000 --bust --sessions 16 --turns 6），做完拆栈。
# 开始条件：本脚本起来以后 series.log 出现 "SW83 END"（宽块核对拆完 083 / 080 的栈），或者 stress/pfab2.go（手动放行）。084 被 kv_ab / 别人占着时，
# pf_ab.sh 自己会等卡空（最多 30 分钟，不杀）。跑完 pf_ab.sh 停 083 和 084。停止文件 stress/stop.pfab（pf_ab.sh 每臂前查）。
# 在 079 上脱离运行：setsid nohup bash pfab2_go.sh > /root/toklin-glm53/tmp_pd-sizing/pfab2_go.out 2>&1 < /dev/null &
L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; S=/root/toklin-glm53/stress
say() { echo "PFAB2 $* $(date +%T)" >> $L/series.log; }
N0=$(wc -l < $L/series.log); rm -f $S/pfab2.go
say "armed: waits for 'SW83 END' (or $S/pfab2.go), then pf_ab2.sh pfab2 with arms all adr adr2 all2 on P 84 + D 83, then specdec's dr2 replays sb0a sb2a sb2b sb0b (until 03:00)"
E3=$(date -d 03:00 +%s); [ $E3 -lt $(date +%s) ] && E3=$((E3 + 86400))
until tail -n +$((N0 + 1)) $L/series.log | grep -q "^SW83 END" || [ -f $S/pfab2.go ]; do
  [ $(date +%s) -gt $E3 ] && { say "no 'SW83 END' by 03:00: nothing started"; exit 1; }
  sleep 20
done
say "go: starting pf_ab2.sh pfab2"
cd $S && PN=84 DN=83 PTREE=/work/n2/sglang-pr-kdafi/python SPEC_ARMS=$T/spec_arms2.txt SGS=sg_screen83c.sh SRARGS="--cap-out 1000 --bust --sessions 16 --turns 6" SPEC_KEEP=0 exec bash $T/pf_ab2.sh pfab2 $T/arms2.txt
