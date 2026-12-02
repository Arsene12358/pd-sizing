#!/bin/bash
# 端到端 AFTER（默认 fx2c）之后的第 1、2 项（总控 12-01 08:4x 排在 fx2b 之后；fx2b 08:46 前端检查没过，总控 09:xx 改成跟 fx2c）。等到下面条件再 exec pf_ab3.sh：
#   本脚本起来以后 series.log 出现 "P16 $AFTER… done"、此刻没有 p16.sh 在跑，并且它正常结束（done 行是 exit 0，或 aiperf 汇总 runs/$AFTER*/client/agentx/*/profile_export_aiperf.json 已在）；
#   失败时不自动起（机器可能要留给 e2e 重跑），由总控 touch stress/pfab3.go 放行。最晚 LATEST（date -d 认的写法，默认 17:00）开始，过了什么都不动。
# P = 084 两个 PP4（树 sglang-pr-kdafi），D = 083 单机 DEP8（自然接受长度），回放客户端和路由器在 079（sg_screen83c.sh）。
# 回放入口 specdec 12-01 上午改：sg_screen83c_cold.sh（请求表 n2hf32c，137 条、32 条假会话，并发 32），参数只留 --cap-out 1000 --bust（原来的 --sessions 16 --turns 6 只回放到 16 条预热请求）。
# 在 079 上脱离运行（必须 setsid）：setsid nohup bash pfab3_go.sh > /root/toklin-glm53/tmp_pd-sizing/pfab3_go.out 2>&1 < /dev/null &
L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; S=/root/toklin-glm53/stress
say() { echo "PFAB3 $* $(date +%T)" >> $L/series.log; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
N0=$(wc -l < $L/series.log); rm -f $S/pfab3.go
AFTER=${AFTER:-fx2c}; E=$(date -d "${LATEST:-17:00}" +%s); [ $E -lt $(date +%s) ] && E=$((E + 86400))
ready() { [ -f $S/pfab3.go ] && return 0
  d=$(tail -n +$((N0 + 1)) $L/series.log | grep -a "^P16 $AFTER[a-z0-9]* done" | tail -n 1); [ -n "$d" ] || return 1
  ps -eo args | grep -q "[p]16.sh" && return 1
  case "$d" in *"done (exit 0)"*) return 0;; esac
  ls /root/toklin-glm53/runs/$AFTER*/client/agentx/*/profile_export_aiperf.json > /dev/null 2>&1; }
say "armed (after $AFTER): waits for 'P16 $AFTER done' with exit 0 or $AFTER's aiperf summary, no p16.sh (or $S/pfab3.go), until $(date -d @$E '+%m-%d %H:%M'); then pf_ab3.sh pfab3 on P 84 + D 83: arms all ?fp8 adr adr2 ?fp8b all2 (FP8 arms only with $S/pfab3.fp8ok), then sb0a sb2a sb2b sb0b, shadow patch, ss0 ss2, revert"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E +%H:%M): nothing started"; exit 1; }
  [ -f $S/stop.pfab ] && { say "stop.pfab present while waiting: nothing started"; exit 1; }
  sleep 30
done
say "go: $(tail -n +$((N0 + 1)) $L/series.log | grep -a "^P16 $AFTER[a-z0-9]* done" | tail -n 1 | cut -c1-60)$( [ -f $S/pfab3.go ] && echo ' (go file)'); starting pf_ab3.sh pfab3"
cd $S && PN=84 DN=83 PTREE=/work/n2/sglang-pr-kdafi/python SPEC_ARMS=$T/spec_arms3.txt SGS=sg_screen83c_cold.sh SRARGS="--cap-out 1000 --bust" exec bash $T/pf_ab3.sh pfab3 $T/arms3.txt
