#!/usr/bin/env python3
"""Prefill kpool indexer without the clean pass (kernels session 2026-12-01). Behind SGLANG_X_IDX_NO_CLEAN=1 (unset = off = today's
call, plus nothing: the switch is read once at import): _kpool_topk_by_row_chunks calls the score kernel with clean_logits=False,
so DeepGEMM does not launch smxx_clean_logits (the kernel that writes -inf outside each row's [start, end) key window of the
[rows, keys] float32 score matrix). The top-k that follows (kpool_fp8_index.topk_from_pooled_history_logits with row_starts) reads
only each row's own window, so the selected positions are the same SET; the ORDER of the top-k output is not stable between two
identical calls even today. Single card, synthetic scores, 1 / 2 / 3 / 5 requests concatenated, the memory outside the windows
poisoned with NaN / +-1e30: sorted per row identical in 12 of 12 (kernels/idxclean.py, kernels/results/20261201-pnext/).
Engine timeline (085, tck): the clean pass is 0.49-0.71 ms per forward on the last stage, about +0.3-0.45 % of the cycle [computed].
NOT yet checked on real tensors, not run in an engine, not through the P single stress. Other callers of _fp8_mqa_logits already
pass clean_logits=False (lines 1062 / 1073 of the base file).
One file, 2 exact substitutions: python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py (digest 7d117e355ec5..., the same
text in the prefill and the decode n2 tree). Cannot be combined with n2_idxdump.py (same file, digest check). Refuses a file with
another digest; backup FILE.before_idxnoclean; engines stopped. Idempotent. The LAST line printed starts with "patched",
"already patched", "reverted" or "nothing to revert".
usage: n2_idxnoclean.py [TREE] [--check | --revert]      default TREE /root/glm53-wideep/n2/sglang-pr
"""

import hashlib, io, os, shutil, sys

args = [x for x in sys.argv[1:] if not x.startswith("--")]
opt = [x for x in sys.argv[1:] if x.startswith("--")]
tree = args[0] if args else "/root/glm53-wideep/n2/sglang-pr"
R = os.path.join(tree, "python/sglang")
md5 = lambda x: hashlib.md5(x.encode()).hexdigest()
EXP = {
    "srt/layers/attention/dsa/dsa_indexer_kpool.py": (
        "7d117e355ec57cda2ad48a34b8ace4e0",
        "df2b68ffe4ac08999c75ebf6f42a8979",
    )
}  # file -> (digest before = n2 tree 11-30, digest after)
SUBS = [
    (
        "srt/layers/attention/dsa/dsa_indexer_kpool.py",
        "from sglang.srt.utils import ceil_align, is_cuda, is_gfx1250_supported, is_hip, is_npu\n",
        'from sglang.srt.utils import ceil_align, is_cuda, is_gfx1250_supported, is_hip, is_npu\n\n# SGLANG_X_IDX_NO_CLEAN=1 (unset = off = today\'s call): the prefill kpool indexer\n# scores without the separate clean pass (smxx_clean_logits, which writes -inf\n# outside each row\'s [start, end) window). The top-k that follows reads only the\n# row\'s own window [row_start, row_start + pool_len), so the selected positions\n# are the same set. Read once, at import.\nimport os as _x_os\n\n_X_IDX_NO_CLEAN = _x_os.environ.get("SGLANG_X_IDX_NO_CLEAN", "0") == "1"\n',
    ),
    (
        "srt/layers/attention/dsa/dsa_indexer_kpool.py",
        "                    ends=logits_ends[rows],\n                    clean_logits=True,\n",
        "                    ends=logits_ends[rows],\n                    clean_logits=not _X_IDX_NO_CLEAN,\n",
    ),
]

state = {}
for f in EXP:
    p = os.path.join(R, f)
    s = io.open(p, encoding="utf-8").read()
    d = md5(s)
    state[f] = (
        "base" if d == EXP[f][0] else "patched" if d == EXP[f][1] else "other " + d[:12]
    )
if "--check" in opt:  # exit 0 only for a known tree: base or patched
    print("check", state)
    sys.exit(0 if set(state.values()) <= {"base", "patched"} else 1)
if "--revert" in opt:
    todo = [f for f in EXP if state[f] == "patched"]
    if not todo:
        print("nothing to revert", state)
        sys.exit(0 if all(v == "base" for v in state.values()) else 1)
    for f in todo:  # every backup must be the file this script replaced, before anything is copied back
        b = os.path.join(R, f) + ".before_idxnoclean"
        if (
            not os.path.isfile(b)
            or md5(io.open(b, encoding="utf-8").read()) != EXP[f][0]
        ):
            print("REFUSED: backup of %s is missing or not the base file" % f)
            sys.exit(1)
    for f in todo:
        p = os.path.join(R, f)
        shutil.copyfile(p + ".before_idxnoclean", p)
    print(
        "reverted",
        {
            f: md5(io.open(os.path.join(R, f), encoding="utf-8").read())[:12]
            for f in EXP
        },
    )
    sys.exit(0)
if all(v == "patched" for v in state.values()):
    print("already patched", {f: EXP[f][1][:12] for f in EXP})
    sys.exit(0)
if not all(v == "base" for v in state.values()):
    print("REFUSED: unexpected file state", state)
    sys.exit(1)
out = {}
for f in EXP:
    s = io.open(os.path.join(R, f), encoding="utf-8").read()
    for g, a, b in SUBS:
        if g != f:
            continue
        if s.count(a) != 1:
            print("REFUSED: expected 1 of %r in %s, found %d" % (a[:60], f, s.count(a)))
            sys.exit(1)
        s = s.replace(a, b)
    compile(s, f, "exec")
    if md5(s) != EXP[f][1]:
        print("REFUSED: result digest of %s is %s" % (f, md5(s)[:12]))
        sys.exit(1)
    out[f] = s
for f, s in out.items():
    p = os.path.join(R, f)
    shutil.copyfile(p, p + ".before_idxnoclean")
    io.open(p, "w", encoding="utf-8").write(s)
print("patched", {f: "%s -> %s" % (EXP[f][0][:12], EXP[f][1][:12]) for f in EXP})
