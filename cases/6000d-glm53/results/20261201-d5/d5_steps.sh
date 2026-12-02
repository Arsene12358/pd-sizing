#!/bin/bash
# D5 / D6 的 ABBA 判读：每臂每档取“rank 上请求数 = 档位”那一列的每步均值（ms）和接受长度。用法：bash d5_steps.sh d5-1-A d5-2-B d5-3-B2 d5-4-A2
for r in "$@"; do
  f=/root/toklin-glm53/runs/$r/steps.log; [ -f $f ] || { echo "$r: no steps.log"; continue; }
  awk -v R=$r '/^STEPS b[0-9]+-w1/ { lv = substr($2, 2) + 0; sub(/-w1/, "", lv); acc = ""; for (i = 1; i <= NF; i++) if ($i == "accept") acc = $(i + 1);
       m = ""; for (i = 1; i <= NF; i++) if ($i == lv ":") { m = $(i + 3); n = $(i + 4) }
       printf "%s b%d step %s ms (%s steps) accept %s\n", R, lv, m, n, acc }' $f
done
