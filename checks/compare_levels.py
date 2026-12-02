#!/usr/bin/env python3
# Compares a component model with the single stress it was built from, level by level.
# Environment-independent: it only reads two JSON files of the same shape and prints the deviations.
#
#   python3 checks/compare_levels.py measured.json modeled.json
#
# Each file: a list of objects, one per level of the single stress, e.g. for a prefill stress
#   [{"level": 2, "req_per_s": 1.28, "ttft_p50_s": 1.09, "ttft_p90_s": 2.01}, {"level": 4, ...}]
# or for a decode stress [{"level": 1, "tpot_ms": 7.82}, {"level": 2, "tpot_ms": 8.55}, ...].
# "level" is whatever the stress stepped (concurrency, requests per card / pool); every other
# numeric field present in both files is compared. No limit is applied: the point is to see a
# model error (a delay counted twice, a missing queue) before any end-to-end run.
import json
import sys


def main():
    if len(sys.argv) != 3:
        print("usage: compare_levels.py measured.json modeled.json")
        return 2
    meas = {r["level"]: r for r in json.load(open(sys.argv[1]))}
    mod = {r["level"]: r for r in json.load(open(sys.argv[2]))}
    levels = [lv for lv in meas if lv in mod]
    if not levels:
        print("两个文件没有共同的档")
        return 2
    worst = (0.0, None, None)
    for lv in levels:
        a, b = meas[lv], mod[lv]
        keys = [
            k
            for k in a
            if k != "level"
            and k in b
            and isinstance(a[k], (int, float))
            and isinstance(b[k], (int, float))
            and a[k]
        ]
        parts = []
        for k in keys:
            d = (b[k] - a[k]) / a[k]
            parts.append(f"{k} 实测 {a[k]:g} 模型 {b[k]:g} {d:+.1%}")
            if abs(d) > abs(worst[0]):
                worst = (d, lv, k)
        print(f"档 {lv}: " + "；".join(parts))
    missing = [lv for lv in meas if lv not in mod]
    if missing:
        print("模型没有算的档：", missing)
    if worst[1] is not None:
        print(f"差得最多：档 {worst[1]} 的 {worst[2]}，{worst[0]:+.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
