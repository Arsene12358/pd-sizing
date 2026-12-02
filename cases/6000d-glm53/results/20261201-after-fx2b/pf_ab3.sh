#!/bin/bash
# pf_ab3.sh = pf_ab2.sh 加四处（12-01，fx2b 之后的第 1、2 项；总控 08:4x 排）：
#   1. 臂名以 '?' 开头的是三投影 FP8 臂（改精度，要用户点头）：走到第一条 '?' 臂时看 stress/pfab3.fp8ok，有就跑所有 '?' 臂，没有就全跳过（只判一次）。
#   2. SPEC_ARMS 里的 '@patch' / '@revert' 两行：P 停着时在 P 节点容器里打 / 还原 prefill 的影子补丁 n2_ringshadow.py；打不上就跳过名字以 ss 开头的臂。
#   3. 占着节点以后，任何退出都收尾（trap）：影子补丁还在就先还原，再停 P、D。看门狗：开始后 DLMIN 分钟停整个进程组（主链一结束它就退）。
#   4. 回放臂起 P 后先等健康；ss 臂把两台 P 日志里 'DFLASH ring shadow' 的行存到 $T/。
#   5. prefill 12-01 上午要的：起 D 之前在 P 节点上只读核对三个补丁（n2_kdafi 应 patched，不是就停；n2_draftrows 应 patched，不是就跳过 adr 臂；
#      n2_ringshadow 应 base，不是就先还原）；每臂记两台 P 最后一行 'KDA FI x-stat' 的 live 和 descriptors，nx 臂 direct 退回 0 时标出来；
#      P 起不来时把报错行存到 $T/<引擎>-a|b.err.txt，不重试。
#   6. 臂名以 '%' 开头的是时间线抓取臂（prefill 12-01 中午要的）：照 11-30 的 pfprof（在途 "20 20"，第 2 档开 torch 抓取，每引擎每段 32 个前向），
#      不计吞吐、不进 ABBA；名字里有 adr、而 adr 臂被跳过时它也跳过；原始 trace 从 P 节点的 prof/<标签> 拷回 079 runs/<标签>/trace/。
#   7. 整条链带着跑的补丁（PATCHES，默认 "nc:n2_idxnoclean.py"；前缀:脚本，空格分开，按顺序打、倒序还原）。nc 臂是 prefill 12-01 中午的 kernels indexer 清理开关 SGLANG_X_IDX_NO_CLEAN=1：起 D 前在 P 节点的树上打 n2_idxnoclean.py（开关不设时走原调用），
#      打不上就跳过 nc 臂；是本链打上的，收尾时节点停了以后还原。每个 nc 臂记引擎日志里含 IDX_NO_CLEAN 的第一行（没有就记“无”）。
#   8. 臂行可以有第 4 栏：给 agx_p3.sh 的 shell 环境（如 CHUNK=8192，P 分块；总控 12-01 中午要的 ck8 臂），空格分开的 K=V，只在这一臂的起机子 shell 里 export。
# 原说明：#1（2026-11-30 夜）：prefill 开关的 P 单压，tck 的做法，两个 P 都不带存储，以同一次起机里的第一臂为基线。
# 在 079 上脱离运行（必须 setsid）：setsid nohup bash pf_ab3.sh RUN ARMS > /root/toklin-glm53/tmp_pd-sizing/RUN.out 2>&1 < /dev/null &
# ARMS 文件每行一臂（按执行顺序写好 ABBA）：名字|XENV（空格分开的 K=V）|PXADD（额外启动参数，可空）。'#' 开头的行跳过。
# 每臂：用 agx_p3.sh 重启 PN 的两个 PP4（L3=0，SPEC=1，PTREE 由环境给，要 export），基础环境照 tck（host-only 检查点、skip empty rope cat、tail checkpoint 2048），等健康，然后 nsp_run2.sh ATTACH=1 压 LEV（默认 "12 20 12 20"）。
# D（DN 单机 DEP8）只在开头起一次，所有臂共用。进度：logs/series.log 的 "PFAB ..." 行；stress/stop.pfab 存在 = 下一臂之前停。
set -u
RUN=$1; ARMS=$2
S=/root/toklin-glm53/stress; L=/root/toklin-glm53/logs; NS=/root/glm53-wideep/stress; T=/root/toklin-glm53/tmp_pd-sizing; W=/root/glm53-wideep
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"; PN=${PN:-84}; DN=${DN:-83}; IPP=10.33.1.$PN; IPD=10.33.1.$DN
LEV=${LEV:-12 20 12 20}; export DUR=${DUR:-120} SKIP=${SKIP:-15}; DLMIN=${DLMIN:-480}; O=$T/$RUN
RS="docker exec toklin-n2 python3 /work/tmp_prefill/n2_ringshadow.py /work/n2/sglang-pr-kdafi"      # prefill 的影子补丁（084 上 md5 47e3c05d536d）
TF=$W/n2/sglang-pr-kdafi/python/sglang/srt
say() { echo "PFAB $RUN $* $(date +%T)" >> $L/series.log; }
md5s() { $H root@$IPP "for f in speculative/dflash_draft_ring.py speculative/dflash_worker_v2.py disaggregation/prefill.py; do echo -n \"\$f \$(md5sum $TF/\$f | cut -c1-12) \"; done"; }
pstop() { $H root@$IPP "docker start toklin-n2 > /dev/null; $NS/node2.sh stop; docker start toklin-n2" > /dev/null 2>&1; sleep 10; }
unshadow() {   # 影子补丁还在就还原（P 先停）；可以重复调用
  [ -f $O/.shadow ] || return 0
  pstop; r=$($H root@$IPP "$RS --revert" 2>&1 | tail -n 1)
  case "$r" in reverted*) rm -f $O/.shadow; say "shadow patch reverted: [$r], files now: $(md5s)";; *) say "shadow patch REVERT FAILED: [$r] (expected 'reverted ...'), files now: $(md5s)";; esac
}
fin() { unshadow; for n in $DN $PN; do $H root@10.33.1.$n "$NS/node2.sh stop" > /dev/null 2>&1; done
  ix=""; for pp in $(echo $PATCHES | tr ' ' '\n' | tac); do pf=${pp%%:*}; ps_=${pp#*:}      # 倒序还原本链打上的补丁
    if [ -f $O/.p_$pf ]; then r=$($H root@$IPP "python3 $W/tmp_pd-sizing/$ps_ $W/n2/sglang-pr-kdafi --revert" 2>&1 | tail -n 1); case "$r" in reverted*) rm -f $O/.p_$pf;; esac; ix="$ix $ps_ revert: [$r];"; else ix="$ix $ps_ not ours, left as it was;"; fi
  done
  say "done: nodes [$DN $PN] stopped, $ix"; }
phealth() { for i in $(seq 1 60); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30000/health)" = 200 ] && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://$IPP:30300/health)" = 200 ] && return 0; sleep 10; done; return 1; }
cd $S; [ -s "$ARMS" ] || { echo "usage: pf_ab3.sh RUN ARMS"; exit 2; }
case " $DN $PN " in *" 81 "*) echo "node 81 is not to be used"; exit 2;; esac
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start it with setsid: the deadline stops this whole process group"; exit 2; }
MAIN=$$; mkdir -p $O; rm -f $O/.fp8 $O/.shadow $O/.noshadow $O/.noadr $O/.p_* $O/.no_*; PATCHES=${PATCHES:-nc:n2_idxnoclean.py mh:n2_mhcrows.py}
# 先只读看卡空不空，空了再动容器：node2.sh stop 会重启 toklin-n2，会杀掉别人在里面做的单卡测量。不空就等，最多 30 分钟，不杀。
for i in $(seq 1 180); do
  busy=""; for n in $DN $PN; do v=$($H root@10.33.1.$n "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1"); [ "${v:-99999}" -le 1000 ] || busy="$busy $n:${v:-?}MiB"; done
  [ -z "$busy" ] && break; [ $i = 1 ] && say "waiting: GPUs in use on [$busy] (not touching the containers)"; sleep 10
done
[ -z "$busy" ] || { say "GPUs still in use after 30 min [$busy]: STOPPED, nothing started"; exit 1; }
for n in $DN $PN; do
  o=$($H root@10.33.1.$n "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ -z "$o" ] || { say "node $n has other containers [$o]: STOPPED, nothing started"; exit 1; }
done
# 从这里起占着节点：任何退出都收尾；看门狗到点停整个进程组（它自己不响应 TERM），再收尾；主链结束后 30 s 内它自己退
trap fin EXIT
DL=$(( $(date +%s) + DLMIN * 60 ))
( trap '' TERM; while [ $(date +%s) -lt $DL ]; do sleep 30; kill -0 $MAIN 2>/dev/null || exit 0; done
  say "deadline $(date -d @$DL +%T) reached: stopping the chain"; kill -TERM -- -$MAIN; sleep 15; fin ) &
for n in $DN $PN; do $H root@10.33.1.$n "docker start toklin-n2; $NS/node2.sh stop" > /dev/null 2>&1; done; sleep 20
say "armed: P on $PN (no store, tree ${PTREE:-default}), DEP8 on $DN, arms $(grep -vc '^#' $ARMS) (FP8 arms '?' run only with $S/pfab3.fp8ok), levels [$LEV] DUR $DUR SKIP $SKIP, deadline $(date -d @$DL +%T); ring files on $PN: $(md5s)"
# 补丁状态（prefill 要的，只读；脚本是 prefill 的原件，从 079 拷到 P 节点 $W/tmp_pd-sizing/）
$H root@$IPP "mkdir -p $W/tmp_pd-sizing"; scp -q -o BatchMode=yes $T/n2_kdafi.py $T/n2_draftrows.py $T/pbatch.awk $(for pp in $PATCHES; do echo $T/${pp#*:}; done) root@$IPP:$W/tmp_pd-sizing/
ck() { $H root@$IPP "python3 $1 $W/n2/sglang-pr-kdafi --check 2>&1 | tail -n 1"; }
c1=$(ck $W/tmp_pd-sizing/n2_kdafi.py); c2=$(ck $W/tmp_pd-sizing/n2_draftrows.py); c3=$(ck $W/tmp_prefill/n2_ringshadow.py)
say "patch check on $PN: n2_kdafi [$c1], n2_draftrows [$c2], n2_ringshadow [$c3]"
case "$c1" in *"'patched'"*) ;; *) say "n2_kdafi is not patched on $PN: every arm would be wrong: STOPPED"; exit 1;; esac
case "$c2" in *"'patched'"*) ;; *) touch $O/.noadr; say "n2_draftrows is not patched on $PN: adr arms SKIPPED (KEPT_ROWS=2 would do nothing)";; esac
case "$c3" in *"'base'"*) ;; *) touch $O/.shadow; say "n2_ringshadow is not base on $PN before the arms: reverting it first"; unshadow;; esac
# 整条链带着跑的补丁（nc：kernels 的 n2_idxnoclean.py，md5 2105d2bf6e08；引擎停着，开关不设时走原调用）。打不上就跳过前缀对应的臂；本链打上的，收尾倒序还原
for pp in $PATCHES; do pf=${pp%%:*}; ps_=${pp#*:}
  r=$($H root@$IPP "python3 $W/tmp_pd-sizing/$ps_ $W/n2/sglang-pr-kdafi" 2>&1 | tail -n 1)
  case "$r" in patched*) touch $O/.p_$pf;; "already patched"*) ;; *) touch $O/.no_$pf;; esac
  say "$ps_ patch on $PN: [$r] ($( [ -f $O/.no_$pf ] && echo "$pf arms SKIPPED" || echo "$pf arms on"); $( [ -f $O/.p_$pf ] && echo 'applied by this chain, reverted at the end' || echo 'not applied by this chain'))"
done
$H root@$IPD "rm -f /root/glm53-wideep/dgk/build_root/*/lock"
# D 和 fx1 的解码一致（fold + BV8、草稿 graph 和 FP8 默认），接受长度不固定（nat），不加 --stream-interval：后面 specdec 的回放用的就是这台，全程不动。
XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8" GRP=1 FP8D=2 READY=1200 $S/agx_d6.sh $RUN-d 8 "$DN" 28 8000000 nat 16384 --init-expert-location /work/placement/ep8_deepseek_agentx.pt > $L/$RUN.d.out 2>&1
grep -a -q "^AGXD $RUN-d .*READY" $L/series.log || { say "decode engine not ready: STOPPED"; exit 1; }
PX="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
run_arm() {      # 一臂：起 P、压、记数。返回 0 = 好，1 = P 起不来，2 = 第 1 臂压完有报错行（给下面的保险用）
    EN=$TG-$NAME-p$PN
    say "arm $k $NAME: boot P, XENV [$AXENV] PXADD [$APX] shell env [${ASH:-}]"
    ([ -n "${ASH:-}" ] && export $ASH; L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048 $AXENV" PXTRA="$PX $APX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
    phealth || { for g in a b; do $H root@$IPP "grep -a -B 3 -A 25 'Traceback\|RuntimeError\|ValueError' /root/glm53-wideep/logs/$EN-$g.node0.log | head -n 120" > $T/$EN-$g.err.txt 2>&1; done
      say "arm $k $NAME: P not healthy after 10 min (error lines in $T/$EN-a|b.err.txt)"; return 1; }
    say "arm $k $NAME: switches in the engine environment: $($H root@$IPP "for t in a b; do for v in $(for x in $AXENV; do echo -n "${x%%=*} "; done); do grep -a -o \"\$v=[^ ]*\" /root/glm53-wideep/logs/$EN-\$t.node0.args 2>/dev/null | tail -n 1; done; done | sort | uniq -c | tr '\n' ' '")"
    say "arm $k $NAME: KDA FI switches line (engine a, first stage): $($H root@$IPP "grep -a -m1 'KDA FI switches' /root/glm53-wideep/logs/$EN-a.node0.log | cut -c1-300")"
    case "$NAME" in mh*) for g in a b; do l=$($H root@$IPP "grep -a -m1 'SGLANG_X_MHC_ROWS' /root/glm53-wideep/logs/$EN-$g.node0.log | cut -c1-240")      # prefill：没有这行 = mHC 行块没生效，这一臂无效
        n=$($H root@$IPP "grep -a -c 'mHC boundary on row blocks is active' /root/glm53-wideep/logs/$EN-$g.node0.log")      # prefill：应是 4（每个段进程一次），少于 4 = 有的段没走到
        say "arm $k $NAME engine $g SGLANG_X_MHC_ROWS line: ${l:-无}$( [ -z "$l" ] && echo ' -> mHC row blocks NOT ACTIVE: arm NOT VALID'); 'is active' lines ${n:-?} of 4$( [ "${n:-0}" -lt 4 ] 2>/dev/null && echo ' (FEWER THAN 4: some stage did not take the path)')"; done;; esac
    case "$NAME" in mh*) ;; *) for g in a b; do c=$($H root@$IPP "grep -a -c 'mHC boundary on row blocks is active' /root/glm53-wideep/logs/$EN-$g.node0.log"); [ "${c:-0}" -gt 0 ] 2>/dev/null && say "arm $k $NAME engine $g: UNEXPECTED $c 'mHC boundary on row blocks is active' lines in a non-mh arm"; done;; esac
    case "$NAME" in nc*) for g in a b; do say "arm $k $NAME engine $g IDX_NO_CLEAN line: $($H root@$IPP "grep -a -m1 'IDX_NO_CLEAN' /root/glm53-wideep/logs/$EN-$g.node0.log | cut -c1-240" | grep . || echo 无)"; done;; esac
    say "arm $k $NAME: FP8 projection lines (engine a): $($H root@$IPP "grep -a -c -i 'fp8 proj\|Releasing the BF16 weights' /root/glm53-wideep/logs/$EN-a.node0.log") lines, last: $($H root@$IPP "grep -a -i 'fp8 proj\|Releasing the BF16 weights' /root/glm53-wideep/logs/$EN-a.node0.log | tail -n 1 | cut -c1-200")"
    U0=$(date -u +%T)
    if [ $PRF = 1 ]; then      # 时间线抓取臂：照 a2_chain 的 pfprof
      ATTACH=1 L3=0 EN=$EN DT=$RUN-d DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_df.pt" PROFK=2 PROFSTEPS=32 ./nsp_run2.sh $TG $PN pset_pp4_fs440.json "20 20" > $L/$TG.nsp.out 2>&1 < /dev/null
      mkdir -p /root/toklin-glm53/runs/$TG/trace; scp -q -r -o BatchMode=yes root@$IPP:/root/glm53-wideep/prof/$TG/. /root/toklin-glm53/runs/$TG/trace/ 2>/dev/null
      say "arm $k $NAME (profile, not scored): $(grep -a "^NSP $TG profile" $L/series.log | tail -n 1 | cut -c1-160); raw traces copied to runs/$TG/trace/ ($(find /root/toklin-glm53/runs/$TG/trace -name '*.trace.json.gz' | wc -l) files), also on $PN:/root/glm53-wideep/prof/$TG/"
      return 0
    fi
    ATTACH=1 L3=0 EN=$EN DT=$RUN-d DN=$DN N=8 DPLACE="--init-expert-location /work/placement/ep8_deepseek_df.pt" ./nsp_run2.sh $TG $PN pset_pp4_fs440.json "$LEV" > $L/$TG.nsp.out 2>&1 < /dev/null
    say "arm $k $NAME: $(grep -a "^NSP $TG in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine: engine-log tok\/s \([0-9.]*\).*errors \([0-9]*\).*/\1:\2(err \3)/' | tr '\n' ' ')"
    say "arm $k $NAME detail: $(grep -a "^NSP $TG in flight" $L/series.log | sed 's/.*in flight \([0-9]*\) per engine.*uncached per request \([0-9.]*\).*first token mean [0-9.]* p50 \([0-9.]*\) p90 \([0-9.]*\).*/\1: uncached per request \2, first token p50 \3 p90 \4;/' | tr '\n' ' ')"      # 总控要的 ck8 判据：每请求现算、首 token
    U1=$(date -u +%T); say "arm $k $NAME: stress window UTC $U0 - $U1 (warm pass and probes included; the level times are in runs/$TG/p$PN/sweep.log CALL lines)"
    for g in a b; do say "arm $k $NAME engine $g log: $($H root@$IPP "grep -a -c 'Traceback\|RuntimeError\|ValueError' /root/glm53-wideep/logs/$EN-$g.node0.log") error lines"; done
    for g in a b; do   # prefill 要的：最后一行 x-stat 的 live 和 descriptors（nx 臂 direct 退回 0 = 描述符不命中 > 40 %，不能当 N2 的数）
      xs=$($H root@$IPP "grep -a 'KDA FI x-stat' /root/glm53-wideep/logs/$EN-$g.node0.log | tail -n 1 | grep -o \"live {[^}]*}\|descriptors ([^)]*) ([^)]*)\" | tr '\n' ' '")
      say "arm $k $NAME engine $g x-stat last: [$xs]"
      case "$NAME:$xs" in nx*"'direct': 0"*) say "arm $k $NAME engine $g: DIRECT FELL BACK TO 0 (descriptor misses > 40 %): NOT VALID as the N2 number";; esac
    done
    for g in a b; do   # prefill 12-01 要的（ck8 用，每臂都记好对比）：计分时段里 Prefill batch 的平均大小；OOM / NotImplementedError 行数；现编内核的行数
      lg=/root/glm53-wideep/logs/$EN-$g.node0.log
      say "arm $k $NAME engine $g: prefill batches in the window [$($H root@$IPP "awk -v A=$U0 -v B=$U1 -f $W/tmp_pd-sizing/pbatch.awk $lg")], OOM / NotImplementedError lines $($H root@$IPP "grep -a -c -i 'OOM\|out of memory\|NotImplementedError' $lg"), 'compiling the kernels for' lines $($H root@$IPP "grep -a -c 'compiling the kernels for' $lg")"
      case "$NAME" in ck8*) $H root@$IPP "grep -a -i 'OOM\|out of memory\|NotImplementedError\|compiling the kernels for\|max_total_num_tokens' $lg | cut -c1-300 | head -n 200" > $T/$EN-$g.ck8lines.txt 2>&1;; esac
    done
    for g in a b; do   # prefill 要的：最后 8 行 KDA FI，和每类前向每段的 GPU ms（pstage.awk，窗口 = 这一臂的压测时段）
      $H root@$IPP "grep -a 'KDA FI' /root/glm53-wideep/logs/$EN-$g.node0.log | tail -n 8; echo ---; awk -v A=$U0 -v B=$U1 -v NS=4 -f /root/glm53-wideep/tmp_prefill/pstage.awk /root/glm53-wideep/logs/$EN-$g.node0.log" > $T/$EN-$g.kda_pstage.txt 2>&1
    done
    ne=0; for g in a b; do c=$($H root@$IPP "grep -a -c 'Traceback\|RuntimeError\|ValueError' /root/glm53-wideep/logs/$EN-$g.node0.log"); ne=$((ne + ${c:-0})); done
    [ $k = 1 ] && [ $ne -gt 0 ] && return 2
    return 0
}
k=0
grep -v '^#' $ARMS | while IFS='|' read -r NAME AXENV APX ASH; do
  [ -n "$NAME" ] || continue; k=$((k + 1)); [ -f $S/stop.pfab ] && { say "stop file present before arm $k $NAME"; break; }
  PRF=0
  case "$NAME" in
    %*) NAME=${NAME#%}; PRF=1;;
    \?*) NAME=${NAME#\?}
         [ -f $O/.fp8 ] || { if [ -f $S/pfab3.fp8ok ]; then echo on > $O/.fp8; else echo off > $O/.fp8; fi; say "FP8 arms: $(cat $O/.fp8) ($S/pfab3.fp8ok $( [ -f $S/pfab3.fp8ok ] && echo present || echo absent) at the first FP8 arm)"; }
         [ "$(cat $O/.fp8)" = on ] || { say "arm $k $NAME: SKIPPED (FP8 arms off)"; continue; };;
  esac
  case "$NAME" in adr*) [ -f $O/.noadr ] && { say "arm $k $NAME: SKIPPED (n2_draftrows not patched)"; continue; };; esac
  sk=""; for pp in $PATCHES; do pf=${pp%%:*}; case "$NAME" in $pf*) [ -f $O/.no_$pf ] && sk=${pp#*:};; esac; done
  [ -n "$sk" ] && { say "arm $k $NAME: SKIPPED ($sk not on the tree)"; continue; }
  tries=1; [ $k = 1 ] && tries=3; rc=1      # 第 1 臂（all）的保险（prefill 12-01 下午）：起不来或有报错行，就倒序还原一个整条链的补丁（先 mh 后 nc），去掉它的臂，再来一次
  for t in $(seq 1 $tries); do
    TG=$RUN-$k; [ $t -gt 1 ] && TG=$RUN-${k}r$t
    run_arm; rc=$?
    [ $rc = 0 ] && break
    [ $t -lt $tries ] || break
    rv=""; for pp in $(echo $PATCHES | tr ' ' '\n' | tac); do pf=${pp%%:*}; [ -f $O/.no_$pf ] || { rv=$pp; break; }; done
    [ -n "$rv" ] || break
    pf=${rv%%:*}; ps_=${rv#*:}; pstop
    r=$($H root@$IPP "python3 $W/tmp_pd-sizing/$ps_ $W/n2/sglang-pr-kdafi --revert" 2>&1 | tail -n 1)
    case "$r" in reverted*|"nothing to revert"*) rm -f $O/.p_$pf;; esac; touch $O/.no_$pf
    say "arm $k $NAME: rc $rc (1 = P not healthy, 2 = error lines after the stress); safety: $ps_ reverted [$r], its arms dropped, arm $k again as $RUN-${k}r$((t + 1))"
  done
  [ $rc = 0 ] || say "arm $k $NAME: rc $rc after $t tries: SKIPPED, going on"
done
# specdec 的自然接受长度回放（specdec/acc_gate_runbook.md）：SPEC_ARMS 文件每行 “名字|XENV|PXADD|标签1 标签2”，每行重起 P 一次，再前台跑回放（SGS，默认 sg_screen.sh）。
# 另有两种特殊行：'@patch'（P 停着时打影子补丁）、'@revert'（P 停着时还原）。
if [ -n "${SPEC_ARMS:-}" ] && [ -s "$SPEC_ARMS" ]; then
  grep -v '^#' $SPEC_ARMS | while IFS='|' read -r NAME AXENV APX TAGS; do
    [ -n "$NAME" ] || continue; [ -f $S/stop.pfab ] && { say "stop file present before spec arm $NAME"; break; }
    if [ "$NAME" = @patch ]; then
      pstop; m=$($H root@$IPP "md5sum $W/tmp_prefill/n2_ringshadow.py | cut -c1-12")
      [ "$m" = 47e3c05d536d ] || { touch $O/.noshadow; say "shadow patch file md5 [$m], not 47e3c05d536d: not applied, ss arms SKIPPED"; continue; }
      say "shadow patch: files before: $(md5s)"
      r=$($H root@$IPP "$RS" 2>&1 | tail -n 1)
      case "$r" in "patched "*"ba566d20569f -> 47f59fc357e0"*|"already patched"*) touch $O/.shadow; say "shadow patch applied: [$r], files now: $(md5s)";;
        *) touch $O/.noshadow; say "shadow patch NOT applied: [$r]; ss arms SKIPPED, files now: $(md5s)";; esac
      continue
    fi
    [ "$NAME" = @revert ] && { [ -f $O/.shadow ] && unshadow || say "no shadow patch to revert"; continue; }
    case "$NAME" in ss*) [ -f $O/.shadow ] || { say "spec arm $NAME: SKIPPED (shadow patch not on the tree)"; continue; };; esac
    sk=""; for pp in $PATCHES; do pf=${pp%%:*}; case "$NAME" in $pf*) [ -f $O/.no_$pf ] && sk=${pp#*:};; esac; done      # 回放臂也看整条链的补丁（如 mhc 要 mh 补丁）
    [ -n "$sk" ] && { say "spec arm $NAME: SKIPPED ($sk not on the tree)"; continue; }
    EN=$RUN-sp-$NAME-p$PN; say "spec arm $NAME: boot P, XENV [$AXENV] PXADD [$APX]"
    (L3=0 XENV="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048 $AXENV" PXTRA="$PX $APX" $S/agx_p3.sh $EN $PN 240 9000000 0.85 32 > $L/$EN.out 2>&1)
    phealth || { say "spec arm $NAME: P not healthy after 10 min: SKIPPED"; continue; }
    for tg in $TAGS; do
      say "spec arm $NAME: ${SGS:-sg_screen.sh} $tg start"
      (cd /root/toklin-glm53/tmp_specdec && BOOT=0 DTAG=$RUN-d PNS=$PN RARGS="${SRARGS:---cap-out 1000}" ./${SGS:-sg_screen.sh} $tg ft-ctl-r8 6 n2hf32 32 > $T/$RUN-sg-$tg.out 2>&1)
      say "spec arm $NAME: sg_screen $tg done: $(grep -a "^SCREEN $tg acceptance" $L/n2_screen.log | tail -n 1 | cut -c1-200)"
      for g in a b; do say "spec arm $NAME $tg engine $g: $($H root@$IPP "grep -a 'DFLASH draft ring kept rows\|KDA FI x-stat' /root/glm53-wideep/logs/$EN-$g.node0.log | tail -n 2 | cut -c1-300 | tr '\n' ' '")"; done
      $H root@$IPP "cat /root/glm53-wideep/logs/$EN-a.node0.args /root/glm53-wideep/logs/$EN-b.node0.args" > $T/$EN.args 2>/dev/null
    done
    case "$NAME" in mh*) for g in a b; do say "spec arm $NAME engine $g: $($H root@$IPP "grep -a -c 'mHC boundary on row blocks is active' /root/glm53-wideep/logs/$EN-$g.node0.log") 'mHC boundary on row blocks is active' lines"; done;; esac      # specdec 要的生效证据
    case "$NAME" in ss*) for g in a b; do $H root@$IPP "grep -a 'DFLASH ring shadow' /root/glm53-wideep/logs/$EN-$g.node0.log" > $T/$EN-$g.shadow.txt 2>&1
      say "spec arm $NAME engine $g: $(grep -c 'DFLASH ring shadow' $T/$EN-$g.shadow.txt) 'DFLASH ring shadow' lines -> $T/$EN-$g.shadow.txt (log stays on $PN: logs/$EN-$g.node0.log)"; done;; esac
  done
  unshadow
  say "SPEC DONE: all replays finished (replay script ${SGS:-sg_screen.sh}, args [${SRARGS:---cap-out 1000}])"
fi
exit 0
