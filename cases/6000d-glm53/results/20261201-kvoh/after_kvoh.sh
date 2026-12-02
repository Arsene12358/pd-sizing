#!/bin/bash
# 11-30 23:2x：kvoh（四臂）在探针前停下以后，删 stress/stop.kvoh，挂 kvoh2.sh（ARMS="" 只跑探针，开始条件和 kvoh.sh 一样：fx2 写出 done、
# p16.sh 不在跑、fx2 的 aiperf 汇总已在或已过 04:00）。用法（079，脱离运行）：setsid nohup bash after_kvoh.sh KVOHPID > after_kvoh.out 2>&1 < /dev/null &
L=/root/toklin-glm53/logs; S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; P0=$1
echo "KVOH after: armed (waits for kvoh.sh pid $P0 to end, then arms kvoh2.sh with the evict probe only, after fx2) $(date +%T)" >> $L/series.log
while kill -0 $P0 2>/dev/null; do sleep 20; done
rm -f $S/stop.kvoh; cd $T && ARMS="" setsid nohup bash kvoh2.sh > kvoh2.out 2>&1 < /dev/null &
sleep 3; echo "KVOH after: kvoh.sh ended, stop.kvoh removed, kvoh2.sh (probe only) armed: $(pgrep -f '^bash kvoh2.sh' | tr '\n' ' ') $(date +%T)" >> $L/series.log
