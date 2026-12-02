#!/bin/bash
# pf_ab2.sh = pf_ab.sh（#1）加三处（11-30 夜里第 1 项用）：回放脚本 SGS、回放参数 SRARGS 可配（D 不在 082 时用 sg_screen83c.sh）；SPEC_KEEP=0 时回放完拆栈。
# 原说明：#1（2026-11-30 夜）：prefill 开关的 P 单压，tck 的做法，两个 P 都不带存储，以同一次起机里的“全关”臂为基线。
# 在 079 上脱离运行：setsid nohup bash pf_ab.sh RUN ARMS > /root/toklin-glm53/tmp_pd-sizing/RUN.out 2>&1 < /dev/null &
# ARMS 文件每行一臂（按执行顺序写好 ABBA）：名字|XENV（空格分开的 K=V）|PXADD（额外启动参数，可空）。'#' 开头的行跳过。
# 每臂：用 agx_p3.sh 重启 085 的两个 PP4（L3=0，SPEC=1，PTREE 由环境给，要 export），基础环境照 tck（host-only 检查点、skip empty rope cat、tail checkpoint 2048），等健康，然后 nsp_run2.sh ATTACH=1 压 LEV（默认 "12 20 12 20"）。
# D（082 单机 DEP8）只在开头起一次，所有臂共用。进度：logs/series.log 的 "PFAB ..." 行；stress/stop.pfab 存在 = 下一臂之前停。
set -u
RUN=$1; ARMS=$2
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; PN=${PN:-85}; DN=${DN:-82}; IPP=10.33.1.$PN; IPD=10.33.1.$DN
LEV=${LEV:-12 20 12 20}; export DUR=${DUR:-120} SKIP=${SKIP:-15}
say() { echo "PFAB $RUN $* $(date +%T)" >> $L/series.log; }
bye() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
# fx1 16:38 已停（MASTER11 fx1 done / E2T fx1 ended），但 fx1_after.sh 没写 "FX1AFTER done ... nodes free" 那一行（e2e 会话中断），所以不再等那一行，只看下面的显存检查。
cd $S; [ -s "$ARMS" ] || { echo "usage: pf_ab.sh RUN ARMS"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
# 先只读看卡空不空，空了再动容器：node2.sh stop 会重启 toklin-n2，会杀掉别人在里面做的单卡测量（例如 kernels 在 085 卡 7 上）。
# 不空就等，最多 30 分钟，不杀。
for i in $(seq 1 180); do
  busy=""; for n in $DN $PN; do v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || busy="$busy $n:${v:-?}MiB"; done
  [ -z "$busy" ] && break; [ $i = 1 ] && say "waiting: GPUs in use on [$busy] (not touching the containers)"; sleep 10
done
[ -z "$busy" ] || { say "GPUs still in use after 30 min [$busy]: STOPPED, nothing started"; exit 1; }
for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done; sleep 20
for n in $DN $PN; do
  v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
  o=$($H root@10.33.1.$n "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ "${v:-99999}" -le 1000 ] && [ -z "$o" ] || { say "node $n is not free (${v:-?} MiB, other containers [$o]): STOPPED, nothing started"; exit 1; }
done
say "armed: P on $PN (no store, tree ${PTREE:-default}), DEP8 on $DN, arms $(grep -vc '^#' $ARMS), levels [$LEV] DUR $DUR SKIP $SKIP"
$H root@$IPD "rm -f /root/glm53-wideep/dgk/build_root/*/lock"
# D 和 fx1 的解码一致（fold + BV8、草稿 graph 和 FP8 默认），接受长度不固定（nat），不加 --stream-interval：#1 之后 specdec 的回放用的就是这台，全程不动。
XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
grep -q "AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: STOPPED"; bye; exit 1; }
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
k=0
grep -v '^#' $ARMS | while IFS='|' read -r NAME AXENV APX; do
  [ -n "$NAME" ] || continue; k=$((k + 1)); [ -f $S/stop.pfab ] && { say "stop file present before arm $k $NAME"; break; }
  EN=$RUN-$k-$NAME-p$PN
  say "arm $k $NAME: boot P, XENV [$AXENV] PXADD [$APX]"
  (L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048 $AXENV" PXTRA="$PX $APX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
  ok=0; for i in $(seq 1 60); do
    [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && { ok=1; break; }; sleep 10; done
  [ $ok = 1 ] || { say "arm $k $NAME: P not healthy after 10 min: SKIPPED"; continue; }
  say "arm $k $NAME: switches in the engine environment: $($H root@$IPP "for t in a b; do grep -a -o '$(echo $AXENV | cut -d= -f1)=[^ ]*' /root/glm53-wideep/logs/$EN-\$t.node0.args 2>/dev/null | head -1; done | tr '\n' ' '")"
  say "arm $k $NAME: KDA FI switches line (engine a, first stage): $($H root@$IPP "grep -a -m1 'KDA FI switches' /root/glm53-wideep/logs/$EN-a.node0.log | cut -c1-300")"
  U0=$(date -u +%T)
  ATTACH=1 L3=0 EN=$EN DT=$RUN-d DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_df.pt" ./nsp_run2.sh $RUN-$k $PN pset_pp4_fs440.json "$LEV" > $L/$RUN-$k.nsp.out 2>&1 < /dev/null
  say "arm $k $NAME: $(grep "NSP $RUN-$k in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine: engine-log tok\/s \([0-9.]*\).*errors \([0-9]*\).*/\1:\2(err \3)/' | tr '\n' ' ')"
  U1=$(date -u +%T); say "arm $k $NAME: stress window UTC $U0 - $U1 (warm pass and probes included; the level times are in runs/$RUN-$k/p$PN/sweep.log CALL lines)"
  for g in a b; do say "arm $k $NAME engine $g log: $($H root@$IPP "grep -a -c 'Traceback\|RuntimeError' /root/glm53-wideep/logs/$EN-$g.node0.log") error lines"; done
  for g in a b; do   # prefill 要的：最后 8 行 KDA FI，和每类前向每段的 GPU ms（pstage.awk，窗口 = 这一臂的压测时段）
    $H root@$IPP "grep -a 'KDA FI' /root/glm53-wideep/logs/$EN-$g.node0.log | tail -n 8; echo ---; awk -v A=$U0 -v B=$U1 -v NS=4 -f /root/glm53-wideep/tmp_prefill/pstage.awk /root/glm53-wideep/logs/$EN-$g.node0.log" > $T/$EN-$g.kda_pstage.txt 2>&1
  done
done
# specdec 的自然接受长度回放（specdec/acc_gate_runbook.md）：SPEC_ARMS 文件每行 “名字|XENV|PXADD|标签1 标签2”，每行重起 P 一次，再前台跑两次 sg_screen.sh。
# sg_screen.sh 会重启 086 的 toklin-cli、在 086 起路由器（agx_r2.sh 82 start），所以必须在 #2（086 的路由器和客户端）结束之后才开始。
if [ -n "${SPEC_ARMS:-}" ] && [ -s "$SPEC_ARMS" ]; then
  for i in $(seq 1 720); do ps -eo args | grep -q "[f]e_ab.sh" || break; sleep 10; done
  grep -v '^#' $SPEC_ARMS | while IFS='|' read -r NAME AXENV APX TAGS; do
    [ -n "$NAME" ] || continue; [ -f $S/stop.pfab ] && { say "stop file present before spec arm $NAME"; break; }
    EN=$RUN-sp-$NAME-p$PN; say "spec arm $NAME: boot P, XENV [$AXENV] PXADD [$APX]"
    (L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048 $AXENV" PXTRA="$PX $APX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
    for tg in $TAGS; do
      say "spec arm $NAME: sg_screen $tg start"
      (cd /root/toklin-glm53/tmp_specdec && BOOT=0 DTAG=$RUN-d PNS=$PN RARGS="${SRARGS:---cap-out 1000}" ./${SGS:-sg_screen.sh} $tg ft-ctl-r8 6 n2hf32 32 > $T/$RUN-sg-$tg.out 2>&1)
      say "spec arm $NAME: sg_screen $tg done: $(grep "SCREEN $tg acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-200)"
      for g in a b; do say "spec arm $NAME $tg engine $g: $($H root@$IPP "grep -a 'DFLASH draft ring kept rows\|KDA FI x-stat' /root/glm53-wideep/logs/$EN-$g.node0.log | tail -n 2 | cut -c1-300 | tr '\n' ' '")"; done
      $H root@$IPP "cat /root/glm53-wideep/logs/$EN-a.node0.args /root/glm53-wideep/logs/$EN-b.node0.args" > $T/$EN.args 2>/dev/null
    done
  done
  [ "${SPEC_KEEP:-1}" = 0 ] && { say "SPEC DONE: all replays finished (replay script ${SGS:-sg_screen.sh}, args [${SRARGS:---cap-out 1000}])"; bye; exit 0; }
  say "SPEC DONE: all replays finished; stack LEFT UP for specdec's reading (it answers 'can stop' or 'replay once more'); D log 082:/root/glm53-wideep/logs/$RUN-d.node0.log"
  exit 0
fi
[ "${KEEP_UP:-0}" = 1 ] && { say "KEEP_UP=1: stack left up for the next step"; exit 0; }
bye
