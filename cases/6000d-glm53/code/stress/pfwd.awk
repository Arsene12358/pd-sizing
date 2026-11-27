# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: counts the forwards and new tokens of one prefill engine in a time window from its log.
# Replace for your environment: the log line format (SGLang's "Prefill batch" lines).
# forwards of one prefill engine inside a time window, from the PP0 "Prefill batch" lines. usage: awk -v A=21:35:00 -v B=22:34:00 -v SEC=3540 -f pfwd.awk LOG
$3 == "PP0" && /Prefill batch/ && $2 >= A && $2 < B {
  for (i = 1; i <= NF; i++) { if ($i == "#new-seq:") s = $(i+1) + 0; if ($i == "#new-token:") t = $(i+1) + 0; if ($i == "#queue-req:") q = $(i+1) + 0; if ($i == "#inflight-req:") f = $(i+1) + 0; if ($i == "#running-req:") r = $(i+1) + 0 }
  n++; T += t; S += s; Q += q; F += f; R += r; b = int(t / 512); if (b > 8) b = 8; H[b]++; if (s > 8) s = 9; HS[s]++
}
END {
  printf "forwards %d = %.2f per s; new tokens %.0f = %.0f per s, %.0f per forward; sequences per forward %.2f; queue %.1f running %.1f inflight %.1f\n", n, n / SEC, T, T / SEC, T / n, S / n, Q / n, R / n, F / n
  printf "share of forwards by new tokens (512 steps, last = 4096):"; for (b = 0; b <= 8; b++) printf " %.3f", H[b] / n; printf "\n"
  printf "share of forwards by sequences (1..8, 9 = more):"; for (s = 1; s <= 9; s++) printf " %.3f", HS[s] / n; printf "\n"
}
