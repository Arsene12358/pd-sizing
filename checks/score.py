#!/usr/bin/env python3
# Scores one end-to-end point against its registered prediction, by the acceptance rules of AGENTS.md.
# It does not depend on any environment: it reads two small JSON files and nothing else.
#
#   python3 checks/score.py predictions.json measured.json
#
# predictions.json (written BEFORE the run, see cases/_template/predictions.json):
#   registered_at  "YYYY-MM-DD HH:MM"
#   sla            {"tpot_ms": 12, "ttft_s": 20, "tolerance": 0.05}
#                  "tpot_ms": null for a tier that has no TPOT target (e.g. "as fast as it goes"); the TPOT limit is then skipped
#   point          free text or object: which ratio, how many lanes, how many GPUs
#   predicted      {"per_gpu": .., "tpot_ms": .., "ttft_s": ..}       tpot / ttft in the statistic the SLA uses
#                  a method that gives no first-token number at this point writes "ttft_s": null and
#                  "ttft_pass": true / false (its verdict); the 30 % rule is then skipped
#   blind_note     optional text: the result already existed, but whoever made the prediction had not seen it
#                  (say how that was ensured); replaces the "registered before the run" rule
#   intermediate   optional {"name": value, ...}, e.g. uncached tokens per request, token rate per prefill engine
# measured.json (written AFTER the run):
#   run_started_at "YYYY-MM-DD HH:MM"
#   per_gpu, tpot_ms, ttft_s, errors
#   intermediate   optional, same names as in the prediction
#
# Exit code 0 = every rule holds, 1 = at least one fails, 2 = bad input.
import json
import sys
from datetime import datetime

LIMIT_TPOT = 0.10  # AGENTS.md: TPOT within 10 %
LIMIT_TPUT = 0.10  # AGENTS.md: throughput within 10 %
LIMIT_TTFT = (
    0.30  # AGENTS.md: first token within 30 %, and the same pass / fail verdict
)


def when(text):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except (TypeError, ValueError):
            pass
    return None


def dev(pred, meas):
    return (pred - meas) / meas


def main():
    if len(sys.argv) != 3:
        print(__doc__ or "usage: score.py predictions.json measured.json")
        return 2
    p = json.load(open(sys.argv[1]))
    m = json.load(open(sys.argv[2]))
    sla, pred = p["sla"], p["predicted"]
    tol = sla.get("tolerance", 0.0)
    ok = True
    rows = []

    def rule(name, good, text):
        nonlocal ok
        ok = ok and good
        rows.append(("合格" if good else "不合格", name, text))

    # 1. the prediction was registered before the run
    t_reg, t_run = when(p.get("registered_at")), when(m.get("run_started_at"))
    if p.get("blind_note"):
        rule("预测先登记", True, "结果先有，但做预测的人没看过：" + p["blind_note"])
    elif t_reg is None or t_run is None:
        rule("预测先登记", False, "缺登记时间或开跑时间")
    else:
        rule(
            "预测先登记",
            t_reg <= t_run,
            f"登记 {p['registered_at']}，开跑 {m['run_started_at']}",
        )

    # 2. does the measured point meet the SLA (the tolerance applies to the measured TPOT only)
    tpot_limit = sla["tpot_ms"] * (1 + tol) if sla.get("tpot_ms") is not None else None
    m_tpot_ok = tpot_limit is None or m["tpot_ms"] <= tpot_limit
    m_ttft_ok = m["ttft_s"] <= sla["ttft_s"]
    m_err_ok = m.get("errors", 0) == 0
    m_ok = m_tpot_ok and m_ttft_ok and m_err_ok
    print(
        f"实测点{'达标' if m_ok else '不达标'}："
        f"TPOT {m['tpot_ms']:.2f} ms"
        + (
            "（这一档没有 TPOT 目标）；"
            if tpot_limit is None
            else f"（上限 {tpot_limit:.2f}）{'过' if m_tpot_ok else '不过'}；"
        )
        + f"首 token {m['ttft_s']:.2f} s（上限 {sla['ttft_s']}）{'过' if m_ttft_ok else '不过'}；"
        f"失败请求 {m.get('errors', 0)} 个{'，过' if m_err_ok else '，不过'}"
    )

    # 3. the prediction's own verdict uses the target itself, and must agree with the measurement on first token
    p_tpot_ok = (
        pred.get("tpot_ms") is None
        or sla.get("tpot_ms") is None
        or pred["tpot_ms"] <= sla["tpot_ms"] * (1 + 1e-9)
    )
    if pred.get("ttft_s") is None:
        if "ttft_pass" not in pred:
            print("predicted.ttft_s 是空的，又没有 ttft_pass")
            return 2
        p_ttft_ok = bool(pred["ttft_pass"])
    else:
        p_ttft_ok = pred["ttft_s"] <= sla["ttft_s"]
    rule(
        "首 token 的达标判断一致",
        p_ttft_ok == m_ttft_ok,
        f"预测{'达标' if p_ttft_ok else '不达标'}，实测{'达标' if m_ttft_ok else '不达标'}",
    )
    if not p_tpot_ok:
        print(
            f"注意：预测的 TPOT {pred['tpot_ms']:.2f} ms 高于目标 {sla['tpot_ms']}，这个点不该被选中"
        )

    # 4. numbers
    for name, key, limit in (
        ("每 GPU 吞吐", "per_gpu", LIMIT_TPUT),
        ("TPOT", "tpot_ms", LIMIT_TPOT),
        ("首 token", "ttft_s", LIMIT_TTFT),
    ):
        if pred.get(key) is None:
            rows.append(
                ("没有数", f"{name}偏差在 ±{limit:.0%} 内", "预测没有给出这个数，跳过")
            )
            continue
        d = dev(pred[key], m[key])
        rule(
            f"{name}偏差在 ±{limit:.0%} 内",
            abs(d) <= limit,
            f"预测 {pred[key]:g}，实测 {m[key]:g}，{d:+.1%}",
        )

    width = max(len(r[1]) for r in rows)
    for verdict, name, text in rows:
        print(f"[{verdict}] {name.ljust(width)}  {text}")

    # 5. intermediate quantities: no limit, they show which stage to go back to
    pi, mi = p.get("intermediate", {}), m.get("intermediate", {})
    common = [k for k in pi if k in mi and mi[k]]
    if common:
        print("中间量（不设限，看差在哪一项）：")
        for k in sorted(common, key=lambda k: -abs(dev(pi[k], mi[k]))):
            print(f"  {k}: 预测 {pi[k]:g}，实测 {mi[k]:g}，{dev(pi[k], mi[k]):+.1%}")

    print(
        "配比对不对不在这里判：看选点上是谁先到头，用相邻配比的上界来确认，见 wiki/ratio-check-two-bounds.md。"
    )
    print("结论：" + ("这个点的预测合格" if ok else "这个点的预测不合格"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
