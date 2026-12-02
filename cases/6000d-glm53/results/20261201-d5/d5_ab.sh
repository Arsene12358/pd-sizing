#!/bin/bash
# D5（12-01，总控 16:0x 排）：D 每步时间，基线 对 “K + kernels 的四个小开关全开”（补丁 n2_dsmall.py，decode 接进 082 的副本树）。
# 做法照 #4（d4_ab.sh）：082 单机 DEP8，P 用 080，nsd_run.sh，BMAX 28，固定接受长度 4.2，每卡 20 / 22 / 24，上下文 174,000；臂序 A B B A，每臂一次起机。
# 总控 16:3x：顺手加每卡 25 / 26 两档（DLEVS，默认 "20 22 24 25 26"），补 D 曲线 24 以上的实测。nsd_run 在某档放不进 KV 池时停在那档，前面各档照用。
# 基线 = fx2d 的 D（W、fastids 开）；两臂都在打了补丁的副本树上（开关不设时走原代码）。判据（总控）：三档平均每步快 >= 1 %，且大于两次 A 之差的 2 倍。
# 开始条件：本脚本起来以后 series.log 出现行首的 "KVOH END:"（kvoh3 收尾行）且没有 kvoh3.sh 在跑；或者 stress/d5ab.go。最晚 LATEST（默认 12-02 08:00）。
#   然后：082 / 080 卡空（最多等 30 分钟，不杀），没有别人的容器；082 上副本树的两个补丁核对（decode 12-01 给的）：n2_dsmall.py --check 退出码 0 且 7 个文件都是 patched，
#   n2_kdaprep.py --check 是 patched；不对就每分钟再查，最多 30 分钟（decode 的建树脚本在 fx2d 交还后才跑），还不对就不起。
# 每臂：起机后读 D 进程的 /proc/<pid>/environ，记下 15 个开关的取值（decode 要的）；第一次 B 臂在预热后抓 30 步 GPU trace（decode 要看采样那项生效没有），拷回 079 runs/<RUN>/trace/。
# 停：stress/stop.d5ab（下一臂之前停）；截止：开始后 DLMIN（默认 180）分钟，看门狗停整个进程组；任何退出都停 082 / 080。
# 在 079 上脱离运行（必须 setsid）：DTREE=... DCHECK='...' setsid -f nohup bash d5_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d5.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
DN=${DN:-82}; PN=${PN:-80}; DTREE=${DTREE:-/work/n2/sglang-pr-dsm/python}; TREEH=/root/glm53-wideep/n2/sglang-pr-dsm
DLMIN=${DLMIN:-180}
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"      # = fx2d 的 D；agx_d6.sh 另外默认带 FA4_RING / DP_DRAFT_GRAPH / HEAD_FP8 / DRAFT_FP8
AX="SGLANG_X_KDA_VERIFY_PREP=0 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=0 SGLANG_X_UNIT_TEMP_SKIP=0 SGLANG_X_EPLB_PAD_MASK=0 SGLANG_X_KDA_SKIP_VALID_CMP=0"
BX="SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1"
VARS="SGLANG_SM120_FP4_MEGA_MOE|DG_SM120_MEGA_MOE_BUILD_DIR|SGLANG_X_KDA_DEFERRED_FOLD|SGLANG_X_KDA_VERIFY_BV|SGLANG_X_DSA_DEC_WIDE_BLOCK|SGLANG_X_FAST_TOKEN_IDS|SGLANG_X_DFLASH_DP_DRAFT_GRAPH|SGLANG_X_DFLASH_DRAFT_FP8|SGLANG_X_DFLASH_FA4_RING|SGLANG_X_DFLASH_HEAD_FP8|SGLANG_X_KDA_VERIFY_PREP|SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT|SGLANG_X_UNIT_TEMP_SKIP|SGLANG_X_EPLB_PAD_MASK|SGLANG_X_KDA_SKIP_VALID_CMP"
say() { echo "D5AB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/d5ab.go
E=$(date -d "${LATEST:-2026-12-02 08:00}" +%s)
ready() { [ -f $S/d5ab.go ] && return 0
  ps -eo args | grep -q "[k]voh3.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^KVOH END:"; }
say "armed: waits for kvoh3's end line (KVOH END at line start, no kvoh3.sh running) or $S/d5ab.go, until $(date -d @$E '+%m-%d %H:%M'); then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels ${DLEVS:-20 22 24 25 26}; B adds [$BX]"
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
pok() {      # decode 给的核对：n2_dsmall（第 3 版，md5 051b2722d3c2）退出码 0 且 7 个 patched；n2_kdaprep 是 patched
  m=$($H root@10.33.1.$DN "md5sum /root/toklin-glm53/tmp_decode/n2_dsmall.py | cut -c1-12"); [ "$m" = 051b2722d3c2 ] || { c1="n2_dsmall.py md5 $m, not 051b2722d3c2 (version 3)"; c2=""; return 1; }
  c1=$($H root@10.33.1.$DN "python3 /root/toklin-glm53/tmp_decode/n2_dsmall.py $TREEH --check 2>&1 | tail -n 1; echo EXIT=\${PIPESTATUS[0]}" 2>&1 | tr '\n' ' ')
  c2=$($H root@10.33.1.$DN "python3 /root/glm53-wideep/stress/n2_kdaprep.py $TREEH --check 2>&1 | tail -n 1" 2>&1)
  case "$c1" in *EXIT=0*) ;; *) return 1;; esac
  [ "$(echo "$c1" | grep -o "'patched'" | wc -l)" = 7 ] || return 1
  case "$c1$c2" in *base*|*other*|*REFUSED*) return 1;; esac
  case "$c2" in *patched*) return 0;; esac; return 1; }
for i in $(seq 1 30); do pok && break; [ $i = 1 ] && say "patch check on $DN not ready yet: dsmall [$c1] kdaprep [$c2]; checking every minute up to 30 min"; sleep 60; done
pok || { say "patch check on $DN failed after 30 min: dsmall [$c1] kdaprep [$c2]: STOPPED, nothing started"; exit 1; }
say "patch check on $DN: dsmall [$c1] kdaprep [$c2]"
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, deadline $(date -d @$DL +%T)"
cd $S; k=0
for A in "A|$AX" "B|$BX" "B2|$BX" "A2|$AX"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=d5-$k-$NAME
  [ -f $S/stop.d5ab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, extra decode env [$X]"
  ( for i in $(seq 1 120); do grep -a -q "^AGXD $RUN-d .*READY" $L/series.log && break; sleep 15; done      # D 起好后读进程环境（decode 要以 /proc/<pid>/environ 为准）
    e=$($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep -E '^($VARS)=' | sort | tr '\\n' ' '")
    say "arm $k $NAME: decode process environ ($(echo "$e" | wc -w) of 15): $e"
    if [ $NAME = B ]; then      # 第一次 B 臂：预热完抓 30 步 GPU trace
      for i in $(seq 1 240); do grep -a -q "^NSD $RUN decode warm:" $L/series.log && break; sleep 15; done
      r=$(curl -s -m 30 -X POST http://10.33.1.$DN:30000/start_profile -H 'Authorization: Bearer toklin' -H 'Content-Type: application/json' \
        -d "{\"num_steps\": 30, \"activities\": [\"GPU\"], \"with_stack\": false, \"record_shapes\": false, \"output_dir\": \"/work/prof/$RUN\"}" 2>&1 | cut -c1-160)
      say "arm $k $NAME: start_profile 30 steps after the warm pass: [$r]"
    fi ) &
  DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE $X" \
    ./nsd_run.sh $RUN $PN dset_dep16_288.json "${DLEVS:-20 22 24 25 26}" 174000 "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null
  say "arm $k $NAME: switches in the decode args: $($H root@10.33.1.$DN "for v in $(for x in $BASE $X; do echo -n "${x%%=*} "; done); do grep -a -o \"\$v=[^ ]*\" /root/glm53-wideep/logs/$RUN-d.node0.args 2>/dev/null | tail -n 1; done | tr '\n' ' '")"
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-600)"
  nf=$(grep -a "^NSD $RUN decode b[0-9]*-w1 does not fit" $L/series.log | tail -n 1 | sed 's/.*decode \(b[0-9]*\)-w1 does not fit.*/\1/')      # decode 要的：放不下时停在哪一档、那时 KV 最满的 rank
  [ -n "$nf" ] && say "arm $k $NAME: stopped at $nf (does not fit the KV pools); KV fullest rank in that call: $(grep -a '^RESULT' /root/toklin-glm53/runs/$RUN/sweep.log | tail -n 1 | python3 -c "import sys, json; l = sys.stdin.read(); j = json.loads(l[l.index('{'):]) if '{' in l else {}; print(j.get('kv_rank_max'), 'fits', j.get('fits'))" 2>/dev/null)"
  case "$NAME" in B*) say "arm $k $NAME: 'UNIT_TEMP_SKIP ... skip the temperature division' lines in the decode logs: $($H root@10.33.1.$DN "cat /root/glm53-wideep/logs/$RUN-d.node*.log 2>/dev/null | grep -a -c 'SGLANG_X_UNIT_TEMP_SKIP: verify target probabilities skip the temperature division'")";; esac
  if [ $NAME = B ]; then mkdir -p /root/toklin-glm53/runs/$RUN/trace; scp -q -r -o BatchMode=yes root@10.33.1.$DN:/root/glm53-wideep/prof/$RUN/. /root/toklin-glm53/runs/$RUN/trace/ 2>/dev/null
    say "arm $k $NAME: trace files copied to runs/$RUN/trace/: $(find /root/toklin-glm53/runs/$RUN/trace -type f | wc -l) (also on $DN:/root/glm53-wideep/prof/$RUN/)"; fi
done
say "END: arms done"
exit 0
