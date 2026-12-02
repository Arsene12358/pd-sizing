#!/usr/bin/env python3
# EXAMPLE from one environment, not a general tool: RTX 6000D, GLM-5.3-Flash (NVFP4), SGLang PP4 prefill + DEP16 decode,
# aiperf 0.13.0, AgentX dataset. It may not run elsewhere as it is; read what it does and write your own (see code/README.md).
# What it does: splits the parallel chains inside a sub-agent into separate streams, as the client runs them.
# Replace for your environment: it is specific to this dataset and client.
"""Chain file with the parallel chains inside a sub-agent made explicit. aiperf's loader emits one child conversation per inner
context chain of a sub-agent (weka_trace.py:493-511, 2057-2066) and runs them in parallel; weka_chains.json keeps one sequential
list per sub-agent. Here the inner requests of a sub-agent are split by TIME (aiperf uses hash-prefix evidence, not available in
the chain file): requests in start order; a request joins the chain that ended last before it started, otherwise opens a new
chain. Every chain becomes its own sub-agent entry with the original marker time, outer index, duration and status.
usage: split_subagents.py IN.json OUT.json"""

import json, sys

D = json.load(open(sys.argv[1]))
n_sa = n_ch = n_multi = 0
for tr in D:
    out = []
    for s in tr["subagents"]:
        n_sa += 1
        if len(s["inner"]) < 2:
            out.append(s)
            n_ch += 1
            continue
        chains = []
        for x in sorted(s["inner"], key=lambda x: x["t"]):
            best = None
            for c in chains:
                e = c[-1]["t"] + c[-1]["api"]
                if e <= x["t"] + 1e-6 and (
                    best is None or e > best[-1]["t"] + best[-1]["api"]
                ):
                    best = c
            if best is None:
                chains.append([x])
            else:
                best.append(x)
        n_ch += len(chains)
        n_multi += len(chains) > 1
        for j, c in enumerate(chains):
            out.append(dict(s, agent_id="%s:c%d" % (s.get("agent_id"), j), inner=c))
    tr["subagents"] = out
json.dump(D, open(sys.argv[2], "w"))
print(
    "sub-agents %d -> chains %d (%d sub-agents with more than one chain)"
    % (n_sa, n_ch, n_multi)
)
