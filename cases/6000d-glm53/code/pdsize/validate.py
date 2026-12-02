#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: compares both sizing modes with measured end-to-end points.
# Replace for your environment: the format of the measured metrics (written from aiperf's export here).
"""Both sizing modes against measured end-to-end points. Two comparisons, kept apart:
  same configuration and lanes   what each mode predicts for the configuration that was run (P:D, lanes) against what was measured
  own pick                       the operating point each mode picks for the SLA against the best measured point that met the SLA
Measured = results/e2e/TAG.metrics.json (aiperf numbers; dryrun/e2e_table.py) or TAG.show (aiperf summary only).
usage: validate.py OUT.md CONFIG.json=TAG:KD:KP:LANES,TAG:... [CONFIG.json=...]        (run from the case directory)"""

import ast, json, os, re, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(here, "..", "results", "e2e")


def measured(tag, gpus):
    f = os.path.join(E, tag + ".metrics.json")
    if os.path.exists(f):
        j = json.load(open(f))
        return dict(
            per_gpu=j["per_gpu"],
            out_tok_s=j["out_tok_s"],
            tpot_p50=j["tpot_p50"],
            tpot_p90=j["tpot_p90"],
            ttft_p50=j["ttft_p50_s"],
            ttft_p90=j["ttft_p90_s"],
            rate=j["qps"],
        )
    S = {}
    for l in open(os.path.join(E, tag + ".show")):
        m = re.match(r"(\w+) (\{.*\})\s*$", l.strip())
        if m:
            S[m.group(1)] = ast.literal_eval(m.group(2))
    g = lambda k, q="avg": S[k][q]
    return dict(
        per_gpu=g("output_token_throughput") / gpus,
        out_tok_s=g("output_token_throughput"),
        tpot_p50=g("inter_token_latency", "p50"),
        tpot_p90=g("inter_token_latency", "p90"),
        ttft_p50=g("time_to_first_token", "p50") / 1000,
        ttft_p90=g("time_to_first_token", "p90") / 1000,
        rate=g("request_throughput"),
    )


def cell(pred, meas, k, nd):
    if pred is None or pred.get("fail"):
        return "无结果（%s）" % (pred or {}).get("fail")
    v = pred.get(k)
    if v is None:
        return "不给"
    return "%.*f (%+.0f %%)" % (nd, v, 100.0 * (v - meas[k]) / meas[k])


out = ["# 两种配比模式对实测", ""]
KEYS = (
    ("per_gpu", "每 GPU 吞吐 tok/s", 1),
    ("tpot_p50", "TPOT p50 ms", 2),
    ("tpot_p90", "TPOT p90 ms", 2),
    ("ttft_p50", "首 token p50 s", 2),
    ("ttft_p90", "首 token p90 s", 2),
)
for spec in sys.argv[2:]:
    cfgp, pts = spec.split("=")
    pts = [p.split(":") for p in pts.split(",")]
    cfg = json.load(open(cfgp))
    od = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(cfgp)), cfg["out"])
    )
    subprocess.run(
        [sys.executable, os.path.join(here, "sizing.py"), cfgp, "at"]
        + ["%s,%s,%s" % (p[1], p[2], p[3]) for p in pts],
        check=True,
        capture_output=True,
    )
    aj = json.load(open(os.path.join(od, "at.json")))
    at = aj["points"]
    sol = (
        json.load(open(os.path.join(od, "solve.json")))
        if os.path.exists(os.path.join(od, "solve.json"))
        else None
    )
    if sol and sol.get("inputs") != aj["inputs"]:
        raise SystemExit(
            "%s: solve.json was made with other inputs than at.json: rerun `sizing.py %s solve`"
            % (od, cfgp)
        )
    sla = cfg["sla"]
    out += [
        "## %s（TPOT %s ≤ %g ms，首 token %s ≤ %g s，实测达标的容差 %g %%）"
        % (
            os.path.basename(cfgp)[:-5],
            sla["tpot_stat"],
            sla["tpot_ms"],
            sla["ttft_stat"],
            sla["ttft_s"],
            100 * sla["tolerance"],
        ),
        "",
        "同配置、同路数（括号里 = 预测比实测高或低多少）：",
        "",
        "| 实测点 | 配置 | 路数 | 指标 | 实测 | 简单模式 | 复杂模式 |",
        "|---|---|---|---|---|---|---|",
    ]
    best = None
    for p, r in zip(pts, at):
        tag, kd, kp, lanes = p[0], int(p[1]), int(p[2]), int(p[3])
        g = r["complex"].get("gpus") or r["simple"].get("gpus")
        m = measured(tag, g)
        for k, name, nd in KEYS:
            out.append(
                "| %s | P:D %d:%d，%d 卡 | %d | %s | %.*f | %s | %s |"
                % (
                    tag,
                    kp,
                    kd,
                    g,
                    lanes,
                    name,
                    nd,
                    m[k],
                    cell(r["simple"], m, k, nd),
                    cell(r["complex"], m, k, nd),
                )
            )
        if (
            m["tpot_" + sla["tpot_stat"]] <= sla["tpot_ms"] * (1 + sla["tolerance"])
            and m["ttft_" + sla["ttft_stat"]] <= sla["ttft_s"]
            and (best is None or m["per_gpu"] > best[1]["per_gpu"])
        ):
            best = (tag, m, kd, kp, lanes, g)
    if sol and best:
        tag, m, kd, kp, lanes, g = best
        out += [
            "",
            "各自选点对达标的最好实测点（%s：P:D %d:%d，%d 卡，%d 路，每 GPU %.1f，TPOT p50 %.2f ms）："
            % (tag, kp, kd, g, lanes, m["per_gpu"], m["tpot_p50"]),
            "",
            "| 模式 | P:D | 卡数 | 路数 | 预测 TPOT p50 | 预测首 token p50 / p90 | 预测每 GPU 吞吐 | 比最好实测 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for mode in ("simple", "complex"):
            pk = sol[mode].get("pick")
            if not pk:
                out.append(
                    "| %s | 无结果：%s | | | | | | |"
                    % (mode, sol[mode].get("fail") or "没有满足 SLA 的配置")
                )
                continue
            out.append(
                "| %s | %d:%d | %d | %.0f | %.2f ms | %.2f / %.2f s | %.1f | %+.0f %% |"
                % (
                    "简单" if mode == "simple" else "复杂",
                    pk["kp"],
                    pk["kd"],
                    pk["gpus"],
                    pk["lanes"],
                    pk["tpot_p50"],
                    pk["ttft_p50"],
                    pk["ttft_p90"],
                    pk["per_gpu"],
                    100.0 * (pk["per_gpu"] - m["per_gpu"]) / m["per_gpu"],
                )
            )
    out.append("")
open(sys.argv[1], "w").write("\n".join(out))
print("\n".join(out))
