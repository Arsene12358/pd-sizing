#!/bin/bash
# D8（2026-12-02，pd-sizing 备稿，待总控批窗口后在 079 上脱离运行）：
# 真实双机 DEP16（082 + 083，16 卡，6.51M 大池，n2_idxdec v2 真实激活，--stream-interval 20 与端到端一致）受控单压曲线与跨卡 alpha 标定脚本。
#
# 设计目标（彻底消灭单机外推、1.073/1.021 魔法乘数与手拍 alpha）：
#   1. P 节点（080，2×PP4，--hicache-size 150）常驻只起一次，dset_dep16_448.json 只 warm 一次，全程 ~40–45 分钟；
#   2. 臂 1（A = 12-02-05 现行六补丁树基准：DK=1 DSM=1 DW=1 DFI=1 DOVL=1 DIDX=1 DSEF=0，BMAX=28 XS=6 reserve=8192 --stream-interval 20）：
#      - 10ms 低并发均衡波：b = 8, 10, 12, 13, 14 @ 150k（填补 ndk16_curve 在 b<16 的外推盲区，直接测准 b=12->13->14 台阶）；
#      - 10ms 低并发不均衡波：u_lo1="13,13,13,13,9x12" (mean=10, excess=3), u_lo2="15,15,15,15,11x12" (mean=12, excess=3)；
#      - 15ms 高并发均衡波：b = 20, 22, 24, 26, 27, 28 @ 165k（实测 6.51M 池下满档斜率与客户端真实 TPOT p50）；
#      - 15ms 高并发不均衡波：u_hi1="28,20,20,20,22x12" (mean=22, excess=6), u_hi2="26x4,18x4,22x8" (mean=22, excess=4)；
#   3. 可选同场臂 2（DO_CAND_ARM=1，默认 0，开 CAND_XENV 如 SGLANG_X_FA4_DRAFT_M32=1 SGLANG_X_DP_KV_DISPATCH=1）：
#      不重启 080 热 P，仅重启 082+083 双机 D（+11 min），复测锚点 b=12, 13, 24, 26 + u_hi2，同场给出新补丁边际净收益；
#   4. 自动汇总写出标准无拟合输入文件 runs/d8-dep16/dep16_1202_measured_curve.json（step = client TPOT p50 * 4.20 及 UNEVEN 实测 alpha）。
#
# 在 079 上脱离运行方式（必须 setsid）：
#   setsid -f nohup bash /root/toklin-glm53/tmp_pd-sizing/d8_dep16_curve.sh --chain-tag=d8_ab.sh > /root/toklin-glm53/tmp_pd-sizing/d8.out 2>&1 < /dev/null
set -u

S=/root/toklin-glm53/stress
L=/root/toklin-glm53/logs
T=/root/toklin-glm53/tmp_pd-sizing
W=/root/glm53-wideep
NS=$W/stress
H="ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30"

DN_LIST=${DN_LIST:-"82 83"}
PN=${PN:-80}
N=16
BMAX=${BMAX:-28}
XS=${XS:-6}
RESERVE=${RESERVE:-8192}
ACC=${ACC:-4.2}
READY=${READY:-1800}
DTREE=${DTREE:-/work/n2/sglang-pr-fx3d/python}
DSET=${DSET:-dset_dep16_448.json}
OUTLEN_LO=${OUTLEN_LO:-3200}
OUTLEN_HI=${OUTLEN_HI:-4200}
CTX_LO=${CTX_LO:-150000}
CTX_HI=${CTX_HI:-165000}
LEVS_LO=${LEVS_LO:-"8 10 12 13 14"}
LEVS_HI=${LEVS_HI:-"20 22 24 26 27 28"}
DO_CAND_ARM=${DO_CAND_ARM:-0}
CAND_XENV=${CAND_XENV:-"SGLANG_X_FA4_DRAFT_M32=1 SGLANG_X_DP_KV_DISPATCH=1"}
DEADLINE_MIN=${DEADLINE_MIN:-75}

IPD="10.33.1.${DN_LIST%% *}"
IPP="10.33.1.$PN"
OUT_ROOT="/root/toklin-glm53/runs/d8-dep16"

say() { echo "D8AB $* $(date +%T)" | tee -a "$L/series.log"; }
[ "$(ps -o pgid= $$ | tr -d ' ')" = "$$" ] || { echo "start d8_dep16_curve.sh with setsid"; exit 2; }
for n in $DN_LIST $PN; do
  [ "$n" = "81" ] && { echo "node 81 is forbidden"; exit 2; }
done

MAIN=$$
SMI_PID=""
rm -f "$S/stop.d8ab"

fin() {
  [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null || true
  for n in $DN_LIST $PN; do $H "root@10.33.1.$n" "$NS/node2.sh stop" >/dev/null 2>&1 || true; done
  say "done: nodes [$DN_LIST $PN] stopped"
}
trap fin EXIT

# Ensure cards are free and no foreign containers exist
for i in $(seq 1 60); do
  busy=""
  for n in $DN_LIST $PN; do
    v=$($H "root@10.33.1.$n" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
    [ "${v:-99999}" -le 1000 ] || busy="$busy $n:${v:-?}MiB"
  done
  [ -z "$busy" ] && break
  [ "$i" = 1 ] && say "waiting for GPUs free on [$busy]"
  [ -f "$S/stop.d8ab" ] && { say "stop.d8ab while waiting: nothing started"; exit 1; }
  sleep 10
done
[ -z "$busy" ] || { say "GPUs still busy [$busy]: STOPPED"; exit 1; }

for n in $DN_LIST $PN; do
  o=$($H "root@10.33.1.$n" "docker ps --format {{.Names}} | grep -v '^toklin-\|^w5efc$\|^etshen-megamoe$' | tr '\n' ' '")
  [ -z "$o" ] || { say "node $n has foreign containers [$o]: STOPPED"; exit 1; }
done

EA=$(( $(date +%s) + DEADLINE_MIN * 60 ))
( trap '' TERM; while [ "$(date +%s)" -lt "$EA" ]; do sleep 20; kill -0 "$MAIN" 2>/dev/null || exit 0; done
  say "deadline reached: stopping chain"; kill -TERM -- -"$MAIN"; sleep 10; fin ) &

mkdir -p "$OUT_ROOT"
cd "$S"
$H "root@$IPP" "ls $NS/../prompts_266k.npy" >/dev/null 2>&1 || { say "prompts_266k.npy missing on $PN: STOPPED"; exit 1; }
scp -q -o BatchMode=yes "$S/dstress_n2.py" "$S/$DSET" "root@$IPP:$NS/" || { say "failed copying client/dset to $PN"; exit 1; }
for n in $DN_LIST; do scp -q -o BatchMode=yes "$S/n2_acc.py" "root@10.33.1.$n:$NS/" || exit 1; done

BASE_XENV="SGLANG_SM120_FP4_MEGA_MOE=lsa_where_reachable DG_SM120_MEGA_MOE_BUILD_DIR=/work/dgk/build_root SGLANG_X_KDA_DEFERRED_FOLD=1 SGLANG_X_KDA_VERIFY_BV=8 SGLANG_X_DSA_DEC_WIDE_BLOCK=1 SGLANG_X_FAST_TOKEN_IDS=1 SGLANG_X_KDA_VERIFY_PREP=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_UNIT_TEMP_SKIP=1 SGLANG_X_EPLB_PAD_MASK=1 SGLANG_X_KDA_SKIP_VALID_CMP=1 SGLANG_X_RDMA_ALLOW_OVERLAP=1 SGLANG_X_DSA_DEC_NATIVE_INDEXER=1"
DEXTRA="--init-expert-location /work/placement/ep16_deepseek_agentx.pt --stream-interval 20 --disaggregation-decode-extra-slots $XS"

P_TAG="d8-shared-p$PN"
BP=""
P_WARMED=0

boot_prefill() {
  local px="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 SGLANG_X_DSA_SKIP_EMPTY_ROPE_CAT=1 SGLANG_X_MAMBA_TAIL_CHECKPOINT=2048"
  local pxtra="--enable-hierarchical-cache --hicache-size 150 --schedule-policy shortest-prefill-first --shortest-prefill-aging-factor 0.05"
  L3=0 XENV="$px" PXTRA="$pxtra" "$S/agx_p3.sh" "$P_TAG" "$PN" 240 9000000 0.85 32 > "$L/$P_TAG.out" 2>&1
  BP=$(grep "AGXP_DONE $P_TAG bootstrap ports" "$L/series.log" | tail -n 1 | sed 's/.*bootstrap ports \([0-9]*\) \([0-9]*\).*/\1,\2/')
  P_WARMED=0
}

p_healthy() {
  [ -n "$BP" ] || return 1
  for hu in "http://$IPP:30000" "http://$IPP:30300"; do
    [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$hu/health")" = 200 ] || return 1
  done
  return 0
}

val_of() {
  tail -n 1 "$1" | python3 -c "import sys,json; l=sys.stdin.read(); j=json.loads(l[l.index('{'):]); print(j.get('$2'))" 2>/dev/null
}

setsid nohup "$S/smi_loop.sh" d8-dep16 "$DN_LIST $PN" >/dev/null 2>&1 < /dev/null &
SMI_PID=$!

run_dep16_arm() {
  local ARM_TAG=$1 EXTRA_ENV=$2 MODE=$3
  local RUN="d8-$ARM_TAG"
  local D="$OUT_ROOT/$ARM_TAG"
  mkdir -p "$D"

  say "arm $ARM_TAG ($MODE): stopping decode [$DN_LIST], keeping prefill $PN"
  for n in $DN_LIST; do
    $H "root@10.33.1.$n" "$NS/node2.sh stop; rm -f /root/glm53-wideep/dgk/build_root/*/lock" >/dev/null 2>&1 || true
  done
  for i in $(seq 1 30); do
    b=""
    for n in $DN_LIST; do
      v=$($H "root@10.33.1.$n" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1")
      [ "${v:-99999}" -le 1000 ] || b="$b $n"
    done
    [ -z "$b" ] && break
    sleep 5
  done

  if ! p_healthy; then
    say "arm $ARM_TAG: booting prefill $P_TAG on $PN in parallel with DEP16 [$DN_LIST]"
    boot_prefill &
    local p_pid=$!
    DTREE="$DTREE" GRP=1 FP8D=2 READY="$READY" XENV="$BASE_XENV $EXTRA_ENV" \
      "$S/agx_d6.sh" "$RUN-d" "$N" "$DN_LIST" "$BMAX" 8000000 "$ACC" "$RESERVE" $DEXTRA > "$L/$RUN.d.out" 2>&1
    wait "$p_pid"
    BP=$(grep "AGXP_DONE $P_TAG bootstrap ports" "$L/series.log" | tail -n 1 | sed 's/.*bootstrap ports \([0-9]*\) \([0-9]*\).*/\1,\2/')
  else
    say "arm $ARM_TAG: reusing warm prefill $P_TAG on $PN, booting DEP16 [$DN_LIST]"
    DTREE="$DTREE" GRP=1 FP8D=2 READY="$READY" XENV="$BASE_XENV $EXTRA_ENV" \
      "$S/agx_d6.sh" "$RUN-d" "$N" "$DN_LIST" "$BMAX" 8000000 "$ACC" "$RESERVE" $DEXTRA > "$L/$RUN.d.out" 2>&1
  fi

  grep -a -q "^AGXD $RUN-d .*READY" "$L/series.log" || { say "arm $ARM_TAG: decode not ready: STOPPED"; return 1; }
  for i in $(seq 1 30); do p_healthy && [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://$IPD:30000/health")" = 200 ] && break; sleep 5; done

  local POOL
  POOL=$(grep "AGXD $RUN-d " "$L/series.log" | tail -n 1 | grep -o 'max_total_num_tokens=[0-9]*' | cut -d= -f2)
  echo "$POOL" > "$D/pool.txt"
  say "arm $ARM_TAG: DEP16 READY, pool=$POOL tokens/rank, reserve=$RESERVE, BMAX=$BMAX, XS=$XS"

  local C="docker exec toklin-n2 python3 /work/stress/dstress_n2.py --set /work/stress/$DSET --prompts /work/prompts_266k.npy --ranks $N --pool $POOL --reserve $RESERVE --pf-conc 3 --prefill http://$IPP:30000,http://$IPP:30300 --boot-host $IPP --boot-port $BP --decode http://$IPD:30000 --outdir /work/out/$RUN-d"

  if [ "$P_WARMED" = 0 ]; then
    echo "CALL warm $(date '+%F %T')" >> "$D/sweep.log"
    $H "root@$IPP" "$C --tag $RUN-warm --mode warm --warmc 2 --read-timeout 240" 2>&1 | grep -E "RESULT|Traceback|Error|rror:" >> "$D/sweep.log"
    say "arm $ARM_TAG warm done: $(tail -n 1 "$D/sweep.log" | cut -c1-240)"
    P_WARMED=1
  fi

  run_w() {
    local wtag=$1 wargs=$2
    [ -f "$S/stop.d8ab" ] && return 1
    echo "CALL $wtag $(date '+%F %T') | $wargs" >> "$D/sweep.log"
    $H "root@$IPP" "$C --tag $RUN-$wtag $wargs" 2>&1 | grep -E "RESULT|Traceback|Error|rror:" >> "$D/sweep.log"
    if [ "$(val_of "$D/sweep.log" fits)" != "True" ]; then
      say "arm $ARM_TAG wave $wtag did not fit: $(tail -n 1 "$D/sweep.log" | cut -c1-200)"
      return 1
    fi
    local w0 w1 A_utc B_utc o
    w0=$(val_of "$D/sweep.log" t_w0); w1=$(val_of "$D/sweep.log" t_w1)
    A_utc=$(date -u -d "@${w0%.*}" +%T 2>/dev/null); B_utc=$(date -u -d "@${w1%.*}" +%T 2>/dev/null)
    o=$($H "root@$IPD" "docker exec toklin-n2 python3 /work/stress/n2_acc.py /work/logs/$RUN-d.node0.log --from=$A_utc --to=$B_utc" 2>&1 | grep "^ALL\|^step")
    echo "STEPS $wtag node0 $A_utc $B_utc | $(echo "$o" | tr '\n' ' ')" >> "$D/steps.log"
    say "arm $ARM_TAG $wtag: client_tpot_p50=$(val_of "$D/sweep.log" tpot_p50)ms p90=$(val_of "$D/sweep.log" tpot_p90)ms kv_max=$(val_of "$D/sweep.log" kv_rank_max) ok=$(val_of "$D/sweep.log" n_ok) err=$(val_of "$D/sweep.log" n_err) | $(echo "$o" | tr '\n' ' ' | cut -c1-200)"
    return 0
  }

  if [ "$MODE" = "full" ]; then
    # 1) Uneven waves first (low-load & high-load alpha measurement)
    run_w "ulo1" "--mode wave --counts 13,13,13,13,9x12 --draw 1 --target $CTX_LO --tol 0.05 --out-len $OUTLEN_LO" || true
    run_w "ulo2" "--mode wave --counts 15,15,15,15,11x12 --draw 1 --target $CTX_LO --tol 0.05 --out-len $OUTLEN_LO" || true
    run_w "uhi1" "--mode wave --counts 28,20,20,20,22x12 --draw 1 --target $CTX_HI --tol 0.05 --out-len $OUTLEN_HI" || true
    run_w "uhi2" "--mode wave --counts 26x4,18x4,22x8 --draw 1 --target $CTX_HI --tol 0.05 --out-len $OUTLEN_HI" || true
    # 2) 10ms tier even curve
    for b in $LEVS_LO; do
      run_w "b${b}" "--mode wave --b $b --draw 1 --target $CTX_LO --tol 0.05 --out-len $OUTLEN_LO" || break
    done
    # 3) 15ms tier even curve
    for b in $LEVS_HI; do
      run_w "b${b}" "--mode wave --b $b --draw 1 --target $CTX_HI --tol 0.05 --out-len $OUTLEN_HI" || break
    done
  else
    # Candidate comparison arm: key anchor waves
    run_w "uhi2" "--mode wave --counts 26x4,18x4,22x8 --draw 1 --target $CTX_HI --tol 0.05 --out-len $OUTLEN_HI" || true
    for b in 12 13; do
      run_w "b${b}" "--mode wave --b $b --draw 1 --target $CTX_LO --tol 0.05 --out-len $OUTLEN_LO" || true
    done
    for b in 24 26; do
      run_w "b${b}" "--mode wave --b $b --draw 1 --target $CTX_HI --tol 0.05 --out-len $OUTLEN_HI" || true
    done
  fi
  return 0
}

# Run Arm A (full curve + uneven alpha on 12-02-05 baseline)
run_dep16_arm "A-base" "" "full" || exit 1

# Optionally run Arm B (candidate patches delta) if requested and >=16 min left
if [ "$DO_CAND_ARM" = 1 ] && [ $(( (EA - $(date +%s)) / 60 )) -ge 16 ]; then
  run_dep16_arm "B-cand" "$CAND_XENV" "cand" || true
fi

# Export zero-fit dep16_1202_measured_curve.json directly from Arm A sweep.log
python3 - "$OUT_ROOT/A-base" "$ACC" > "$OUT_ROOT/dep16_1202_measured_curve.json" <<'PY'
import json, os, re, sys

d_dir, acc = sys.argv[1], float(sys.argv[2])
pool = int(open(os.path.join(d_dir, "pool.txt")).read().strip())
even = {}
uneven_raw = {}

with open(os.path.join(d_dir, "sweep.log")) as fh:
    cur_tag = None
    for ln in fh:
        if ln.startswith("CALL "):
            cur_tag = ln.split()[1]
        elif "RESULT" in ln and cur_tag and "{" in ln:
            j = json.loads(ln[ln.index("{"):])
            if not j.get("fits"):
                continue
            step_ms = round(float(j["tpot_p50"]) * acc, 3)
            if re.match(r"^b\d+$", cur_tag):
                even[int(cur_tag[1:])] = dict(tpot_p50=float(j["tpot_p50"]), step_ms=step_ms, kv_max=j.get("kv_rank_max"))
            elif cur_tag.startswith("u"):
                uneven_raw[cur_tag] = dict(tpot_p50=float(j["tpot_p50"]), step_ms=step_ms, kv_max=j.get("kv_rank_max"))

# Compute measured alpha (ms per step per request of excess) from uneven waves against even baselines
spec_u = {
    "ulo1": (10, 3.0, "13x4,9x12"),
    "ulo2": (12, 3.0, "15x4,11x12"),
    "uhi1": (22, 6.0, "28,20,20,20,22x12"),
    "uhi2": (22, 4.0, "26x4,18x4,22x8"),
}
alpha_pts = {}
uneven_list = []
for k, (b_mean, exc, desc) in spec_u.items():
    if k in uneven_raw and b_mean in even:
        a_val = round(max(0.0, (uneven_raw[k]["step_ms"] - even[b_mean]["step_ms"]) / exc), 3)
        uneven_list.append(dict(tag=k, counts=desc, mean_b=b_mean, excess=exc, step_ms=uneven_raw[k]["step_ms"], even_step_ms=even[b_mean]["step_ms"], alpha=a_val))
        alpha_pts.setdefault(float(b_mean), []).append(a_val)

alpha_curve = [[b, round(sum(vs) / len(vs), 3)] for b, vs in sorted(alpha_pts.items())]
doc = dict(
    source="d8_dep16_curve.sh (controlled DEP16 2-node single stress on 082+083, --stream-interval 20, pinned acc=%.2f, zero E2E fitting)" % acc,
    acc=acc,
    pool_bmax28=pool,
    curve=[[b, even[b]["step_ms"]] for b in sorted(even)],
    tpot_p50_by_b={str(b): even[b]["tpot_p50"] for b in sorted(even)},
    alpha=alpha_curve,
    uneven=uneven_list,
)
print(json.dumps(doc, indent=2))
PY

say "END: exported zero-fit curve to $OUT_ROOT/dep16_1202_measured_curve.json"
exit 0
