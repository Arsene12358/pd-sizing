#!/bin/bash
# D6（12-01 晚，总控 16:4x 排）：D 每步时间，RDMA 后端的 overlap（主机提前准备下一步）放开前后。接在 D5 之后，082 单机 DEP8 + P 080。
# 先数值核对（decode 的脚本 NUMCHECK，开 / 关各一遍，判据 decode 和 specdec 事先写下），最后一行含 PASS 才做单压；否则停。
# 单压照 D5：nsd_run.sh，BMAX 28，固定接受长度 4.2，dset_dep16_288，每卡 20 / 22 / 24 / 25 / 26，上下文 150,000（decode 18:5x 改；D5 是 174,000，不比绝对值），臂序 A B B A。
#   A = AX（默认 = D5 的 B 臂：fx2d 的 D + K + 小开关；和 decode 定），B = A + OVX（overlap 的开关，decode 给）。
# 开始条件：本脚本起来以后 series.log 出现行首的 D5 收尾行（"D5AB END:" 或 "D5AB done:"）且 d5_ab.sh 不在跑；或者 stress/d6ab.go。最晚 LATEST。
#   然后：082 / 080 卡空（最多等 30 分钟），没有别人的容器；三个补丁核对（pok，见下），不过就不起；numcheck_ovl.sh 的 md5 要是 NCMD5。
# 停：stress/stop.d6ab；截止 DLMIN（默认 240）分钟；任何退出都停 082 / 080。
# decode 12-01 傍晚给的五样（已写成默认值）：树 sglang-pr-ovl（= sglang-pr-dsm 再打 n2_rdmaovl）；三个补丁核对（dsmall 第 3 版 7 个 patched、kdaprep、rdmaovl，
#   脚本 md5 051b2722d3c2 / fb351b6ac079）；OVX = SGLANG_X_RDMA_ALLOW_OVERLAP=1（起机解析参数时读）；数值核对 numcheck_ovl.sh（md5 a15ab821c07b，最后一行 NUMCHECK PASS / FAIL）；
#   A = D5 的 B 配置（K + 四个小开关），B = A + overlap。每臂跑完核 D 日志里 'disable_overlap_schedule'：开臂 False、关臂 True，不对就停。
# 17:xx 改：数值核对换成 decode 的第 2 版（16:3x 定稿 md5 972c39d0d618，加了“每条请求开关输出 token 数逐条相同”；之前 49bc7ae9284a，每臂自己起 P / D，调 specdec 的 ovl_check.sh 回放 242 条，约 1 h 20 min），
#   它会重启 086 的 toklin-cli、在里面起路由器，所以起它之前要总控确认 086 那段时间空着：stress/d6.086ok（最多等 60 分钟，没有就停，节点照常放）。截止改 300 分钟。
# 16:5x 改（decode）：n2_rdmaovl.py 第 2 版（md5 230d1494aff4，多改 disaggregation/decode.py：overlap 下结束的请求多跑一步、写回旧槽的延迟折叠记录，新请求并进批时再清一次），
#   --check 要两项都是 patched；之后接 decode 的“请求不断进出时 overlap 省多少”（dchurn.sh d6c，md5 b74cf7540112，分析 dchurn_ana.py 58116ee51e25；
#   定速 15 req/s（18:2x decode 改：测量那遍输出不截，md5 0f863cb460b1）、每臂 480 s、读最后 300 s，臂 CHURN_ARMS 默认 "0 1 0 1"，约 2 h；也用 086，跑前再看一次 stress/d6.086ok）。截止改 450 分钟。
#   18:0x 总控调次序：数值核对 → 进出测量 → 定速 ABBA；数值核对不过，后两段都不跑。
#   数值核对第 3 版（md5 40f7393b3b7c，17:xx 改标签后 3ddd10b3671c，三次起机：关 → 开不带修复（只记录）→ 开带修复，D 用槽一直占满的配置，约 1 h 50 min）。截止改 330 分钟。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash d6_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d6.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; T=/root/toklin-glm53/tmp_pd-sizing; NS=/root/glm53-wideep/stress; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
DN=${DN:-82}; PN=${PN:-80}; DLMIN=${DLMIN:-450}
DTREE=${DTREE:-/work/n2/sglang-pr-ovl/python}; TREEH=/root/glm53-wideep/n2/sglang-pr-ovl; OVX=${OVX:-SGLANG_X_RDMA_ALLOW_OVERLAP=1}
NUMCHECK=${NUMCHECK:-bash /root/toklin-glm53/tmp_decode/numcheck_ovl.sh d6n}; NCMD5=${NCMD5:-3ddd10b3671c}; TD=/root/toklin-glm53/tmp_decode
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"
AX=${AX:-SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1}
pok() {      # decode 给的三个补丁核对（dgnative 的 --check 会显示 other，不用它判）
  m=$($H root@10.33.1.$DN "md5sum $TD/n2_dsmall.py $TD/n2_rdmaovl.py | cut -c1-12 | tr '\n' ' '")
  [ "$m" = "051b2722d3c2 230d1494aff4 " ] || { pc="script md5 [$m], not [051b2722d3c2 230d1494aff4]"; return 1; }
  c1=$($H root@10.33.1.$DN "python3 $TD/n2_dsmall.py $TREEH --check 2>&1 | tail -n 1; echo EXIT=\${PIPESTATUS[0]}" 2>&1 | tr '\n' ' ')
  c2=$($H root@10.33.1.$DN "python3 /root/glm53-wideep/stress/n2_kdaprep.py $TREEH --check 2>&1 | tail -n 1" 2>&1)
  c3=$($H root@10.33.1.$DN "python3 $TD/n2_rdmaovl.py $TREEH --check 2>&1 | tail -n 1; echo EXIT=\${PIPESTATUS[0]}" 2>&1 | tr '\n' ' ')
  pc="dsmall [$c1] kdaprep [$c2] rdmaovl [$c3]"
  case "$c1" in *EXIT=0*) ;; *) return 1;; esac; case "$c3" in *EXIT=0*) ;; *) return 1;; esac
  [ "$(echo "$c1" | grep -o "'patched'" | wc -l)" = 7 ] || return 1
  case "$c1$c2$c3" in *base*|*other*|*REFUSED*|*FAIL*) return 1;; esac
  case "$c2" in *patched*) ;; *) return 1;; esac
  [ "$(echo "$c3" | grep -o "'patched'" | wc -l)" = 2 ] || return 1      # 第 2 版：moe_hook.py 和 disaggregation/decode.py 两项
  return 0; }
say() { echo "D6AB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
MAIN=$$; N0=$(wc -l < $L/series.log); rm -f $S/d6ab.go
E=$(date -d "${LATEST:-2026-12-02 08:00}" +%s)
ready() { [ -f $S/d6ab.go ] && return 0
  ps -eo args | grep -q "[d]5_ab.sh" && return 1
  tail -n +$((N0 + 1)) $L/series.log | grep -a -q "^D5AB END:\|^D5AB done:"; }
say "armed: waits for D5's end (its own end line at line start, no d5_ab.sh running) or $S/d6ab.go, until $(date -d @$E '+%m-%d %H:%M'); then the numeric check, then arms A B B A on DEP8 $DN (tree $DTREE), P $PN, acc 4.2, levels ${DLEVS:-20 22 24 25 26}; B adds [$OVX]"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.d6ab ] && { say "stop.d6ab present while waiting: nothing started"; exit 1; }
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
pok || { say "patch check on $DN not passed: $pc: STOPPED, nothing started"; exit 1; }
say "patch check on $DN: $pc"
m=$(md5sum $TD/numcheck_ovl.sh 2>/dev/null | cut -c1-12); [ "$m" = "$NCMD5" ] || { say "numcheck_ovl.sh md5 [$m], not [$NCMD5] (decode said it may change it; re-arm with NCMD5=<new>): STOPPED, nothing started"; exit 1; }
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, deadline $(date -d @$DL +%T); numeric check first"
cd $S
for i in $(seq 1 120); do [ -f $S/d6.086ok ] && break; [ $i = 1 ] && say "waiting for $S/d6.086ok (control confirms 086 is free for the numeric check's router and replay), up to 60 min"; [ -f $S/stop.d6ab ] && break; sleep 30; done
[ -f $S/d6.086ok ] || { say "no $S/d6.086ok within 60 min: numeric check not run: STOPPED"; exit 1; }
bash -c "$NUMCHECK" > $T/d6n.numcheck.out 2>&1; nc=$(tail -n 1 $T/d6n.numcheck.out | cut -c1-300)
say "numeric check: [$nc]"
case "$nc" in *PASS*) ;; *) say "numeric check did not pass: no stress arms"; exit 1;; esac
# decode 18:2x 给的事后读数（只读，不碰节点）：NUMJUDGE 1 / 2 / 3（总控 18:1x 的三种情形）。3 = 带修复对不上（含温度 0 文本），按总控的规则停；读不出就照 numcheck 的 PASS 往下走
nj=""; [ "$(md5sum $TD/numjudge.sh 2>/dev/null | cut -c1-12)" = 71c5bc36054c ] && nj=$(bash $TD/numjudge.sh d6n $T/d6n.numcheck.out 2>&1 | tail -n 1 | cut -c1-300)
say "numeric judge: [${nj:-not run (numjudge.sh missing or md5 not 71c5bc36054c)}]"
case "$nj" in "NUMJUDGE 3"*) say "the fixed overlap arm does not match off (NUMJUDGE 3): no further parts"; exit 1;; esac
# decode 18:0x 加的：请求不断进出时 overlap 实际省多少（定速波次的 ABBA 会高估，因为有新请求并进批的那一轮主机要等在飞的整步）。
# 总控 18:0x 调次序：数值核对 → 这一段 → 定速 ABBA（明早定下一轮要的是计分负载下的收益；ABBA 给 25 / 26 档的每步，放最后）。这一段跳过或失败都接着跑 ABBA。
CH=skipped
if [ -f $S/stop.d6ab ]; then say "stop file present before the churn part: skipped"
elif [ ! -f $S/d6.086ok ]; then say "no $S/d6.086ok before the churn part (it uses 086's router and client): skipped"
else
  m=$(md5sum $TD/dchurn.sh $TD/dchurn_ana.py | cut -c1-12 | tr '\n' ' ')
  if [ "$m" != "0f863cb460b1 58116ee51e25 " ]; then say "dchurn scripts md5 [$m], not [0f863cb460b1 58116ee51e25]: churn skipped"
  else
    say "churn part: dchurn.sh d6c, ARMS [${CHURN_ARMS:-0 1 0 1}], RATE 15, SECS 480, MEAS 300 (measured pass not cut)"
    RATE=15 SECS=480 MEAS=300 ARMS="${CHURN_ARMS:-0 1 0 1}" bash $TD/dchurn.sh d6c > $T/d6c.out 2>&1; rc=$?; CH="exit $rc"
    say "churn part exit $rc: $(tail -n 3 $TD/d6c/summary.txt 2>/dev/null | cut -c1-200 | tr '\n' ' ')"
    say "churn part NOT VALID marks (an arm below 23 decoding per card): $(grep -a -c 'NOT VALID' $TD/d6c/summary.txt 2>/dev/null)"
  fi
fi
k=0
for A in "A|$AX SGLANG_X_RDMA_ALLOW_OVERLAP=0" "B|$AX $OVX" "B2|$AX $OVX" "A2|$AX SGLANG_X_RDMA_ALLOW_OVERLAP=0"; do
  IFS='|' read -r NAME X <<< "$A"; k=$((k + 1)); RUN=d6-$k-$NAME
  [ -f $S/stop.d6ab ] && { say "stop file present before arm $k $NAME"; break; }
  say "arm $k $NAME: start, extra decode env [$X]"
  DN=$DN N=8 BMAX=28 ACC=4.2 DTREE=$DTREE DPLACE="--init-expert-location /work/placement/ep8_deepseek_agentx.pt" DXENV="$BASE $X" \
    ./nsd_run.sh $RUN $PN dset_dep16_288.json "${DLEVS:-20 22 24 25 26}" ${DCTX:-150000} "" "" > $L/$RUN.nsd.out 2>&1 < /dev/null      # decode 18:5x：上下文 150,000（DEP8 每 rank 池 441 万，174k 时 25 / 26 放不下）
  say "arm $k $NAME: switches in the decode args: $($H root@10.33.1.$DN "for v in $(for x in $BASE $X; do echo -n "${x%%=*} "; done); do grep -a -o \"\$v=[^ ]*\" /root/glm53-wideep/logs/$RUN-d.node0.args 2>/dev/null | tail -n 1; done | tr '\n' ' '")"
  say "arm $k $NAME: steps: $(grep -a '^STEPS' /root/toklin-glm53/runs/$RUN/steps.log 2>/dev/null | cut -c1-140 | tr '\n' ';' | cut -c1-700)"
  ov=$($H root@10.33.1.$DN "grep -a -m1 -o \"'disable_overlap_schedule': [A-Za-z]*\" /root/glm53-wideep/logs/$RUN-d.node0.log")      # decode：开臂 False，关臂 True
  want=True; case "$NAME" in B*) want=False;; esac
  say "arm $k $NAME: [$ov] (want $want)"
  case "$ov" in *"$want"*) ;; *) say "arm $k $NAME: overlap setting not as wanted: STOPPED"; exit 1;; esac
done
say "ABBA arms done"
say "END: churn $CH (results in $TD/d6c/summary.txt and ana.*.txt), ABBA arms done"
exit 0
