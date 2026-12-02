#!/bin/bash
# fx3 的让路（总控 12-01 22:0x）：stress/fx3.go 出现以后，让 pdsizing 今晚的几条链尽快让出机器，fx3 才起得来（e2e 的 fx3_wait.sh 要等 079 上没有 *_ab*.sh 链在跑）。
# D6、SE 正在跑，脚本本身不能改（bash 边读边跑），所以用这个小进程配合各链已有的停止文件：
#   sb_ab.sh / mt_ab.sh 在等：touch stop.sbab / stop.mtab，它们在等待里就退出（什么都没起）；MT 要是已在压，另停它当前那一臂的 nsd_run，它在下一臂前停、收尾。
#   D6：只在第 2 段（带进出的测量）做完以后（tmp_pd-sizing/d6.seg2.done 在）才动：touch stop.d6ab，正在压的定速 ABBA 那一臂的 nsd_run 停掉；D6 在下一臂前停、收尾。
#       第 2 段没做完时不动它（总控的规矩：fx3 要等第 2 段的数）。
#   SE（总控 22:3x 改：fx3.go 出现后 10 分钟内四条都要退出）：touch stop.seab；正在跑短遍（a / b 原样回放、g / h 温度 0）就等这一遍完（最多 8 分钟），
#       别的（评测、logprobs、ABBA 某一臂、起机）立刻停：先 TERM 评测 / 回放脚本、清 079 容器里 SE 标签的回放进程，再整组 KILL SE（连同看门狗，免得它再去停 083 / 084），
#       自己停 083 / 084 的栈、写一行（没跑的几遍明早补，A 已跑完的不丢）。
#   各链都退出以后写一行 "YIELD fx3: d6 se sb mt all exited HH:MM:SS"（总控 22:2x 定，e2e 和总控认它）就结束。到 12-02 08:00 都没有 fx3.go 就自己退出，四条链照原计划跑。不碰别人的进程，只认 pdsizing 自己的链。
# 在 079 上脱离运行：setsid -f nohup bash fx3gate.sh > /root/toklin-glm53/tmp_pd-sizing/fx3gate.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
say() { echo "FX3GATE $* $(date +%T)" >> $L/series.log; }
EA=$(date -d "${DEADLINE_AT:-2026-12-02 08:00}" +%s)
running() { pgrep -f "^bash $1_ab.sh" > /dev/null; }
say "armed: when $S/fx3.go appears, makes pdsizing's chains (d6 after its part 2, se after the current pass, mt, sb) give their nodes back"
until [ -f $S/fx3.go ]; do [ $(date +%s) -gt $EA ] && { say "no fx3.go by $(date -d @$EA '+%m-%d %H:%M'): ended"; exit 0; }; sleep 20; done
say "fx3.go seen: stopping the waiting chains, D6 after its part 2, SE after its current pass"
touch $S/stop.sbab $S/stop.mtab $S/stop.seab
N1=$(wc -l < $L/series.log); sed=0; d6=0; G0=$(date +%s)
while running d6 || running se || running mt || running sb; do
  [ $(date +%s) -gt $EA ] && { say "08:00 reached with chains still running: ended"; exit 0; }
  # MT 在压：停当前那一臂
  if running mt && pgrep -f "^/bin/bash ./nsd_run.sh mt-" > /dev/null; then pkill -TERM -f "^/bin/bash ./nsd_run.sh mt-"; say "MT was stressing: its current arm stopped (stop.mtab ends it before the next arm)"; fi
  # D6：第 2 段做完以后才动
  if [ $d6 = 0 ] && running d6 && [ -f $T/d6.seg2.done ]; then
    touch $S/stop.d6ab; d6=1
    pgrep -f "^/bin/bash ./nsd_run.sh d6-" > /dev/null && { pkill -TERM -f "^/bin/bash ./nsd_run.sh d6-"; say "D6 was in its fixed-rate ABBA: the current arm stopped"; }
    say "D6 past its part 2: stop.d6ab touched (it skips MT and the ABBA, stops 082 / 080 and writes its end line)"
  fi
  [ $d6 = 1 ] && pgrep -f "^/bin/bash ./nsd_run.sh d6-" > /dev/null && pkill -TERM -f "^/bin/bash ./nsd_run.sh d6-"
  # SE（总控 22:3x 改）：fx3.go 出现后 10 分钟内要退出。正在跑短遍（a / b 的原样回放、g / h 温度 0）就等这一遍完（最多 SHORTMAX 分钟）；
  #   别的情形（评测、logprobs、ABBA 某一臂、起机）立刻停：先给评测 / 回放发 TERM（acc_eval.sh 收到会清容器里的评测进程），再清 079 容器里 SE 标签的回放进程，再整组停 SE、停 083 / 084 的栈。
  if [ $sed = 0 ] && running se; then
    last=$(grep -a "^SEAB" $L/series.log | tail -n 1)
    short=0; case "$last" in *"natural "*": "*" start"*) case "$last" in *"greedy passes"*|*"sg_screen"*) short=1;; esac;; esac
    [ $short = 1 ] && [ $(( $(date +%s) - G0 )) -gt $(( ${SHORTMAX:-8} * 60 )) ] && short=0
    l=$(tail -n +$((N1 + 1)) $L/series.log | grep -a -E "^SEAB natural .*: .*( done| skipped)" | head -n 1)
    if [ $short = 0 ] || [ -n "$l" ]; then
      pkill -TERM -f "acc_eval.sh se1201" 2>/dev/null; pkill -TERM -f "greedy_pass.sh [01] se-nat" 2>/dev/null; sleep 5
      docker exec toklin-cli pkill -TERM -f -- "--tag (sf[01][a-z]|se1201)" > /dev/null 2>&1
      g=$(pgrep -f "^bash se_ab.sh" | head -n 1); g=$(ps -o pgid= -p $g | tr -d ' ')
      kill -KILL -- -$g 2>/dev/null; pkill -f "smi_loop.sh se-" 2>/dev/null; sleep 3
      for n in 83 84; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done
      echo "SEAB stopped by the fx3 gate during [$(echo "$last" | cut -c1-110)]${l:+ after [$(echo "$l" | cut -c1-80)]}: nodes [83 84] stopped; the passes not run (see the natural lines above) are left for the morning on 083 + 084 $(date +%T)" >> $L/series.log
      sed=1
    fi
  fi
  sleep 15
done
say "all of pdsizing's chains have ended: nodes are theirs to take"
echo "YIELD fx3: d6 se sb mt all exited $(date +%T)" >> $L/series.log      # 总控 22:2x 定的认法：e2e 和总控都认这一行
