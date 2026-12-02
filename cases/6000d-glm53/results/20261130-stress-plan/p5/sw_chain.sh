#!/bin/bash
# #4 之后 specdec 的宽块核对（2026-11-30 夜，总控 19:1x 派的；只在 W 过了 #4 的判据时做）：083 单机 DEP8（W 开、接受长度不固定）+ 080 两个 PP4（不带存储，off）+ 086 的路由器，
# 前台跑 specdec 的 sg_screen83c.sh 两次（sw1a、sw1b）：路由器和回放用 079 本机的 toklin-cli（e2e 借的），不碰 086，所以不等 A2。做完不拆栈，等 specdec 回话；
# 回话后我 touch sw.down，链拆栈并写 “SW83 END …”。e2e 的 fx2 等待链认 “SW83 END” 开头的行（取消、起机失败、拆完栈三种情况都写）。
# 开始条件：d4_ab.sh 结束，并且 sw.go 存在（我判完 W 过线后 touch；没过线就 touch sw.skip）。在 079 上脱离运行。
set -u
S=/root/toklin-glm53/stress; T=/root/toklin-glm53/tmp_pd-sizing; L=/root/toklin-glm53/logs; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
say() { echo "SW83 $* $(date +%T)" >> $L/series.log; }
cd $S; say "armed: waits for d4_ab.sh to end and for sw.go (or sw.skip); absolute deadline 00:45 (e2e / control: fx2 waits for SW83 END)"
# 兜底（e2e / 总控 11-30 晚）：到 00:45 还没写过 SW83 END，就停 083 和 080、写 END、结束本链，免得 fx2 干等。
ME=$$; DL=$(date -d "tomorrow 00:45" +%s); [ $(( DL - $(date +%s) )) -gt 86400 ] && DL=$(date -d "today 00:45" +%s)
( sleep $(( DL - $(date +%s) )); grep -q "^SW83 END" $L/series.log && exit 0
  for n in 83 80; do $H root@10.33.1.$n "/root/glm53-wideep/stress/node2.sh stop" > /dev/null 2>&1; done
  say "END: stopped at 00:45 by the deadline (083 / 080 stopped)"; pkill -P $ME; kill $ME ) &
for i in $(seq 1 2160); do ps -eo args | grep -q "[d]4_ab.sh" || break; sleep 10; done
for i in $(seq 1 720); do [ -f $T/sw.go ] || [ -f $T/sw.skip ] && break; sleep 10; done
[ -f $T/sw.go ] || { say "skipped (sw.skip, or no go file in 2 h): nothing started"; say "END: cancelled, nothing started, 083 / 080 untouched"; exit 0; }
for n in 83 80; do v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || { say "node $n not free (${v:-?} MiB): STOPPED"; say "END: STOPPED before boot, nothing started"; exit 1; }; done
$H root@10.33.1.83 "rm -f /root/glm53-wideep/dgk/build_root/*/lock"
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
(L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048" PXTRA="$PX" $S/agx_p3.sh sw-p80 80 240 9000000 0.85 32 > $L/sw-p80.out 2>&1) &
PB=$!
DTREE=/work/n2/sglang-pr-dtest/python READY=1200 GRP=1 FP8D=2 XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_DSA_DEC_WIDE_BLOCK_MIN_ROWS=1" \
  $S/agx_d6.sh sw-d 8 "83" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/sw-d.out 2>&1
wait $PB
grep -q "AGXD sw-d .*READY" $L/series.log || { say "decode sw-d not ready: STOPPED"; for n in 83 80; do $H root@10.33.1.$n "/root/glm53-wideep/stress/node2.sh stop" > /dev/null 2>&1; done; say "END: STOPPED, decode not ready; 083 / 080 stopped"; exit 1; }
$H root@10.33.1.83 "cat /root/glm53-wideep/logs/sw-d.node0.args" > $T/sw-d.args 2>/dev/null
say "stack up (D sw-d on 83: W on, MIN_ROWS 1, acc nat; P sw-p80 off); switch lines in the args: $(grep -c 'DSA_DEC_WIDE_BLOCK' $T/sw-d.args); replay on 079's toklin-cli"
for tg in sw1a sw1b; do
  say "sg_screen83 $tg start"
  (cd /root/toklin-glm53/tmp_specdec && BOOT=0 DTAG=sw-d PNS=80 RARGS="--cap-out 1000" ./sg_screen83c.sh $tg ft-ctl-r8 6 n2hf32 32 > $T/sw-$tg.out 2>&1)
  say "sg_screen83 $tg done: $(grep "SCREEN $tg acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-200)"
done
say "SPEC83 DONE: stack LEFT UP for specdec's reading (D log 83:/root/glm53-wideep/logs/sw-d.node0.log, args in tmp_pd-sizing/sw-d.args)"
# 等 specdec 回话：sw.down（拆栈）或 sw.again（我手动重起 D 成 W 关再回放，那时链不管）；最多等 1 h，到点就拆
for i in $(seq 1 360); do [ -f $T/sw.down ] && break; sleep 10; done
for n in 83 80; do $H root@10.33.1.$n "/root/glm53-wideep/stress/node2.sh stop" > /dev/null 2>&1; done
say "END: replays done, stack stopped (083 / 080 free; 079's toklin-cli router stopped by the replay script's own end or left to e2e)"
