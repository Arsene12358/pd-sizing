#!/bin/bash
# SB（12-02 清早，总控 19:4x 排）：共享专家改 FP8 以后，在 B 配置（6 个 FP8 形状）上重量 SPEED-Bench coding 的接受长度；同一套栈、同一天也量 A 配置（4 个形状）作对照。
# 只是测量：结果是“B 配置下固定接受长度该取多少”，不代表共享专家 FP8 进了 fx3。做法和判读归 specdec（官方口径：block 6，草稿 ft-ctl-r8，同当初量出 4.20 的那次）。
# 栈：083 单机 DEP8 做 D（树 sglang-pr-dtest，自然接受长度，agx_d6.sh 的 nat：--decode-log-interval 1，不带 --stream-interval），084 两个 PP4 做 P（照 fx2d，三项同开）；
#   客户端和路由器在 086 的 toklin-cli（请求集 out/cap/sbcoding 只在 086 上）。P 只起一次；D 先起 A、量两遍，再只重起 D 为 B、量两遍（总控 20:1x：一遍对一遍只分得清 2 % 以上的差）。
#   标签 A = sf0s sf0t，B = sf1s sf1t。D 每 rank 名额 20（同量出 4.20 的 sb6；specdec 20:1x），reserved 16384，ring 1，grouping 1，fp8dense 2。
# 入口：specdec 的 sg_screen83l.sh（497e1c303d2a；客户端 086、读 083 的解码日志、等回放结束最多 35 分钟），BOOT=0 DTAG=<D 标签> PNS=84，请求集 sbcoding，并发 1，不加 RARGS。
#   它开头会重启 086 的 toklin-cli，所以每遍前查 086 上没有别的回放。
# 开始条件：没有 stress/fx3.go，没有 p16.sh / fx3_wait.sh 在跑（总控 22:0x，不撞 fx3）；se_ab.sh、kvoh4.sh 都不在跑，D6 链不在跑或已做完前两段（tmp_pd-sizing/d6.seg2.done，总控 20:4x），且 086 的 toklin-cli 里没有在跑的回放或 aiperf；或者 stress/sbab.go。
#   最早 EARLIEST（默认 12-02 05:30），最晚 LATEST（默认 12-02 07:30）开始。然后：083 / 084 卡空（最多等 30 分钟，不杀），没有别人的容器；083 树上 n2_dsawide.py --check 是 patched。
# 停：stress/stop.sbab；截止 DLMIN（默认 140，总控 20:5x：全程约 115 分钟，留够最后一遍 sf1t）分钟；任何退出都停 083 / 084。
# 在 079 上脱离运行（必须 setsid）：setsid -f nohup bash sb_ab.sh > /root/toklin-glm53/tmp_pd-sizing/sb.out 2>&1 < /dev/null
set -u
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing; H="ssh -n -o BatchMode=yes -o ConnectTimeout=10"; TS=/root/toklin-glm53/tmp_specdec
DN=${DN:-83}; PN=${PN:-84}; CN=86; IPP=10.33.1.$PN; DTREE=${DTREE:-/work/n2/sglang-pr-dtest/python}; TREEH=/root/glm53-wideep/n2/sglang-pr-dtest; DLMIN=${DLMIN:-140}
BASE="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1"
SHB=24896x4096,4096x8192,4096x16384,16384x1536,4096x4096,4096x2048
BASEX="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048"
PALL="SGLANG_X_KDA_FI_OUT_VIEW=1 SGLANG_X_KDA_FI_DIRECT=1 SGLANG_X_KDA_FI_PACK=1 SGLANG_X_KDA_FI_DESC_CACHE=1024"
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
say() { echo "SBAB $* $(date +%T)" >> $L/series.log; }
fin() { for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done; say "done: nodes [$DN $PN] stopped"; }
phealth() { for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && return 0; sleep 10; done; return 1; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
[ -s $TS/sg_screen83l.sh ] || { echo "$TS/sg_screen83l.sh missing"; exit 2; }
MAIN=$$; rm -f $S/sbab.go
E0=$(date -d "${EARLIEST:-2026-12-02 05:30}" +%s); E=$(date -d "${LATEST:-2026-12-02 07:30}" +%s)
busy86() { $H root@10.33.1.$CN "docker exec toklin-cli pgrep -f 'n2_replay|sd_replay|aiperf' | head -n 3 | tr '\n' ' '"; }
ready() { [ -f $S/sbab.go ] && return 0
  [ $(date +%s) -lt $E0 ] && return 1
  ps -eo args | grep -q "[s]e_ab.sh\|[k]voh4.sh" && return 1
  ps -eo args | grep -q "[d]6_ab.sh" && [ ! -f $T/d6.seg2.done ] && return 1
  [ -f $S/fx3.go ] && return 1; pgrep -f "p16\.sh|fx3_wait\.sh" > /dev/null && return 1      # 总控 22:0x：不撞 fx3（它要 080 / 082 / 083 / 084 / 086）      # 总控 20:4x：D6 的第 1、2 段（用 086）完了就行，后面两段不用 086
  [ -z "$(busy86)" ]; }
say "armed: waits until se_ab.sh and kvoh4.sh have ended and the D6 chain is past its parts 1 and 2 and 086's toklin-cli runs no replay (not before $(date -d @$E0 '+%m-%d %H:%M')), or $S/sbab.go, until $(date -d @$E '+%m-%d %H:%M'); then SPEED-Bench coding (sbcoding, one at a time) on D $DN nat (20 per rank): A (4 FP8 shapes) sf0s sf0t, then B (6 shapes) sf1s sf1t, P $PN, client 0$CN"
until ready; do
  [ $(date +%s) -gt $E ] && { say "not started by $(date -d @$E '+%m-%d %H:%M'): nothing started"; exit 1; }
  [ -f $S/stop.sbab ] && { say "stop.sbab present while waiting: nothing started"; exit 1; }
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
c=$($H root@10.33.1.$DN "python3 $NS/n2_dsawide.py $TREEH --check 2>&1 | tail -n 1")
say "dsawide check on $DN: [$c]"
case "$c" in *"'patched'"*) case "$c" in *base*|*other*) say "tree $TREEH not as decode said: STOPPED, nothing started"; exit 1;; esac;; *) say "tree $TREEH not as decode said: STOPPED, nothing started"; exit 1;; esac
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
say "start: nodes [$DN $PN] free, 086 client idle, deadline $(date -d @$DL +%T)"
cd $S
dcheck() {   # $1 = 运行名，$2 = 臂名：起机后的生效证据
  lg=/root/glm53-wideep/logs/$1-d.node0.log
  say "$2: distinct BF16-released shapes $($H root@10.33.1.$DN "grep -a -o 'Releasing the BF16 weights of shape ([0-9, ]*)' $lg | sort -u | wc -l") (A 4, B 6); $($H root@10.33.1.$DN "grep -a -o 'DFLASH draft FP8 copies: [0-9]*' $lg | head -n 1"); ValueError lines $($H root@10.33.1.$DN "grep -a -c ValueError $lg"); decode process SIMULATE_ACC variables $($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep -c '^SGLANG_SIMULATE_ACC'"), FP8 shapes in its environ [$($H root@10.33.1.$DN "p=\$(pgrep -f launch_server | head -n 1); [ -n \"\$p\" ] && tr '\\0' '\\n' < /proc/\$p/environ | grep '^SGLANG_PREFILL_FP8_PROJ_SHAPES=' | cut -d= -f2")]"; }
PUP=0
for A in "A|sf0s sf0t|" "B|sf1s sf1t|$SHB"; do
  IFS='|' read -r NAME TGS SH <<< "$A"; RUN=sb-nat-$NAME
  [ -f $S/stop.sbab ] && { say "stop file present before $NAME"; break; }
  if [ $PUP = 0 ]; then for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done
  else $H root@10.33.1.$DN "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; fi
  sleep 20
  $H root@10.33.1.$DN "rm -f /root/glm53-wideep/dgk/build_root/*/lock"
  say "$NAME: boot D (nat, FP8SHAPES [${SH:-default 4}])$([ $PUP = 0 ] && echo " and P on $PN" || echo ", P on $PN kept running")"
  if [ -n "$SH" ]; then FP8SHAPES=$SH DTREE=$DTREE XENV="$BASE" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 20 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
  else DTREE=$DTREE XENV="$BASE" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 20 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1; fi
  grep -a -q "^AGXD $RUN-d .*READY" $L/series.log || { say "$NAME: decode engine not ready: skipped"; continue; }
  dcheck $RUN "$NAME"
  if [ $PUP = 0 ]; then (L3=0 PTREE=/work/n2/sglang-pr-kdafi/python XENV="$BASEX $PALL" PXTRA="$PX" $S/agx_p3.sh $RUN-p$PN $PN 240 9000000 0.85 32 > $L/$RUN-p$PN.out 2>&1); fi
  phealth || { say "$NAME: P not healthy after 10 min: skipped"; continue; }
  PUP=1
  lg=/root/glm53-wideep/logs/$RUN-d.node0.log
  for TG in $TGS; do
    [ -f $S/stop.sbab ] && { say "stop file present before $TG"; break; }
    [ -z "$(busy86)" ] || { say "$NAME: 086's toklin-cli is running a replay [$(busy86)]: $TG skipped (not touching it)"; continue; }
    say "$NAME: SPEED-Bench coding $TG start (sg_screen83l.sh md5 $(md5sum $TS/sg_screen83l.sh | cut -c1-12))"
    (cd $TS && BOOT=0 DTAG=$RUN-d PNS=$PN bash sg_screen83l.sh $TG ft-ctl-r8 6 sbcoding 1 > $T/sb-sg-$TG.out 2>&1 < /dev/null)
    say "$NAME: $TG done: $(grep -a "^SCREEN $TG " $L/n2_screen.log | grep -a "REPLAY\|BLOCKED" | tail -n 1 | cut -c1-200)"
    say "$NAME: $TG acceptance: $(grep -a "^SCREEN $TG acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-260)"
    say "$NAME: after $TG, decode log: Traceback $($H root@10.33.1.$DN "grep -a -c Traceback $lg"), AssertionError $($H root@10.33.1.$DN "grep -a -c AssertionError $lg"), retract $($H root@10.33.1.$DN "grep -a -c -i retract $lg")"
  done
done
say "END: SPEED-Bench A / B done"
exit 0
