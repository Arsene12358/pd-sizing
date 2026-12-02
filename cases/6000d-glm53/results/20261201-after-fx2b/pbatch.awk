# 引擎日志里 "Prefill batch" 行的平均 #new-token 和 #new-seq（prefill 12-01 要的，确认前向的大小）。
# -v A=HH:MM:SS -v B=HH:MM:SS 只算这段时间（日志时间是 UTC，和 pf_ab3.sh 的 U0 / U1 一样）；不给就算整个日志。
/Prefill batch/ {
  tm = substr($2, 1, 8); if (A != "" && (tm < A || tm > B)) next
  if (match($0, /#new-seq: [0-9]+/)) s += substr($0, RSTART + 10, RLENGTH - 10)
  if (match($0, /#new-token: [0-9]+/)) { t += substr($0, RSTART + 12, RLENGTH - 12); n++ }
}
END { if (n) printf "%d batches, mean #new-token %.0f, mean #new-seq %.2f", n, t / n, s / n; else printf "no Prefill batch lines" }
