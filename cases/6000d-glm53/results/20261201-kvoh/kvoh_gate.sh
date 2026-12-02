#!/bin/bash
# kvoh 提前到 11-30 夜里（总控 21:5x：fx2 推到 01:30 以后，085 / 082 在 A2 完后空着；开销四臂加 kvcache 的探针今晚跑，01:55 前收尾）。
# A2 链（会停 085 和 082）和 kv_ab（它的 D 是 082 上的 pfab-d）两个进程都退出以后，touch stress/kvoh.go；已经挂着的 kvoh.sh 看到它就开始。
# 用法（079，脱离运行）：setsid nohup bash kvoh_gate.sh A2PID KVABPID > kvoh_gate.out 2>&1 < /dev/null &
L=/root/toklin-glm53/logs; S=/root/toklin-glm53/stress; PA=$1; PK=$2
say() { echo "KVOH gate: $* $(date +%T)" >> $L/series.log; }
say "armed: touches kvoh.go once the A2 chain (pid $PA) and kv_ab (pid $PK) have both ended"
for i in $(seq 1 480); do kill -0 $PA 2>/dev/null || kill -0 $PK 2>/dev/null || break; sleep 30; done
if kill -0 $PA 2>/dev/null || kill -0 $PK 2>/dev/null; then say "A2 / kv_ab still running after 4 h: no go file"; exit 1; fi
touch $S/kvoh.go; say "A2 chain and kv_ab ended: kvoh.go touched"
