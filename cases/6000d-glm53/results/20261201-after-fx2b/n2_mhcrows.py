#!/usr/bin/env python3
"""mHC boundary on row blocks (kernels session 2026-12-01). Behind SGLANG_X_MHC_ROWS=<blocks>[:<splits>] (unset = off = today's
calls; read once at import): at the attention -> FFN boundary of a layer (GlmNext hc_ffn_post_pre, which today returns None above
16 tokens so that hc_post and hc_pre run one after the other on all rows), hc_post and the hc_pre that follows it run on
<blocks> row blocks, every kernel writing into slices of full-size outputs. The slice of the new residual stream that hc_post
just wrote (134 MB for 4,096 rows, more than the L2 cache) is then still cached when the two hc_pre kernels read it.
<splits> = split-K count of the TF32 mixing GEMM per block.
Single card, 4,096 rows, 22 boundaries in a row with a 256 MB read-modify-write between them standing in for the layer
(kernels/mhcbench.py, kernels/results/20261201-w4a4/): today 0.403 ms per boundary; 2 blocks with the full-size split count
(what SGLANG_X_MHC_ROWS=2 gives) 0.401 ms, BIT-IDENTICAL, no gain; 2:4 -> 0.336 ms, 2:8 -> 0.307 ms, 4:16 -> 0.321 ms, NOT
bit-identical: the layer input differs in about 0.1 % of the elements by one bf16 step, the mixing weights by ~1e-5, the same
size of difference as between two split counts of today's kernel (the count already depends on the row count).
So the useful settings change the outputs slightly: they need the acceptance-length check before any throughput run.
The first boundary that takes the path logs one warning line ("SGLANG_X_MHC_ROWS: mHC boundary on row blocks is active").
NOT run in an engine. Covers one of the two boundary kinds per layer (the FFN -> next-layer attention boundary is untouched).
Falls back to the plain sequence when any precondition fails (see x_mhc_post_pre_rows), below
SGLANG_X_MHC_ROWS_MIN_TOKENS (2048) rows, and when the layer is built without hc_ffn_post_pre.
Two files, 2 exact substitutions: python/sglang/kernels/ops/layernorm/mhc.py (bb668e73f564...) and
python/sglang/srt/models/glm5_next.py (118bc56e8527...), digests of the n2 prefill tree copy on GPU019 (2026-12-01). Use a COPY
of the tree. Refuses other digests; backups FILE.before_mhcrows; engines stopped. Idempotent. The LAST line printed starts with
"patched", "already patched", "reverted" or "nothing to revert".
usage: n2_mhcrows.py [TREE] [--check | --revert]      default TREE /root/glm53-wideep/n2/sglang-pr
"""

import hashlib, io, os, shutil, sys

args = [x for x in sys.argv[1:] if not x.startswith("--")]
opt = [x for x in sys.argv[1:] if x.startswith("--")]
tree = args[0] if args else "/root/glm53-wideep/n2/sglang-pr"
R = os.path.join(tree, "python/sglang")
md5 = lambda x: hashlib.md5(x.encode()).hexdigest()
EXP = {
    "kernels/ops/layernorm/mhc.py": (
        "bb668e73f5646d5d8af74021694e78a4",
        "ecaebdf1aa8bd21b17ba0133919f32c9",
    ),
    "srt/models/glm5_next.py": (
        "118bc56e85272d710e019324b5b40558",
        "b12e4f74b4e9e458318051658c1a4a60",
    ),
}  # file -> (digest before = n2 prefill tree 12-01, digest after)
SUBS = [
    (
        "kernels/ops/layernorm/mhc.py",
        "def mhc_post(\n    x: torch.Tensor,\n    residual: torch.Tensor,\n    post_layer_mix: torch.Tensor,\n    comb_res_mix: torch.Tensor,\n) -> torch.Tensor:\n",
        '# SGLANG_X_MHC_ROWS=<blocks>[:<splits>] (unset = off): at an attention -> FFN boundary\n# of a prefill chunk, run hc_post and the hc_pre that follows it on <blocks> row\n# blocks one after the other, each kernel writing into slices of full-size outputs\n# (no concatenation). The block of the new residual that hc_post just wrote is\n# still in the L2 cache when the two hc_pre kernels read it. <splits> is the\n# split-K count of the mixing GEMM per block; without it the count of the full\n# row count is used and the outputs are bit-identical to hc_post + hc_pre (but\n# then there is no gain: the GEMM of a block fills too few SMs). With another\n# count the outputs differ as they do between two split counts today (TF32\n# summation order). Only for at least SGLANG_X_MHC_ROWS_MIN_TOKENS (2048) rows.\n# Read once, at import.\nimport os as _x_os\n\n_X_MHC_ROWS = _x_os.environ.get("SGLANG_X_MHC_ROWS", "")\n_X_MHC_ROWS_BLOCKS = int(_X_MHC_ROWS.split(":")[0]) if _X_MHC_ROWS else 0\n_X_MHC_ROWS_SPLITS = int(_X_MHC_ROWS.split(":")[1]) if ":" in _X_MHC_ROWS else 0\n_X_MHC_ROWS_MIN = int(_x_os.environ.get("SGLANG_X_MHC_ROWS_MIN_TOKENS", "2048"))\n\n\ndef x_mhc_post_pre_rows(\n    layer_out: torch.Tensor,\n    residual: torch.Tensor,\n    post: torch.Tensor,\n    comb: torch.Tensor,\n    fn: torch.Tensor,\n    hc_scale: torch.Tensor,\n    hc_base: torch.Tensor,\n    rms_eps: float,\n    hc_eps: float,\n    hc_post_mult_value: float,\n    sinkhorn_repeat: int,\n    norm_weight,\n    norm_eps,\n):\n    """hc_post(layer_out, residual, post, comb) followed by hc_pre(fn, ...) of the\n    result, on row blocks. residual [n, hc, h] bf16, post [n, hc] and comb\n    [n, hc, hc] fp32, layer_out [n, h] bf16. Returns (next_residual [n, hc, h],\n    layer_input [n, h], post_mix [n, hc], comb_mix [n, hc * hc]) or None when the\n    caller must run the plain sequence."""\n    n, hc_mult, hidden_size = residual.shape\n    if (\n        _X_MHC_ROWS_BLOCKS <= 0\n        or n < _X_MHC_ROWS_MIN\n        or norm_weight is None\n        or norm_eps is None\n        or not _use_tilelang_mhc_post()\n        or not _use_tilelang_mhc_pre()\n        or not _use_deep_gemm_hc_prenorm()\n        or _use_aiter_mhc()\n        or is_dsa_prefill_cp_interleave()\n        or residual.dtype != torch.bfloat16\n        or layer_out.dtype != torch.bfloat16\n        or fn.dtype != torch.float32\n        or not residual.is_contiguous()\n        or not layer_out.is_contiguous()\n        or not post.is_contiguous()\n        or not comb.is_contiguous()\n    ):\n        return None\n    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm\n\n    hc_hidden_size = hc_mult * hidden_size\n    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult\n    device = residual.device\n    next_residual = torch.empty_like(residual)\n    post_mix = torch.empty(n, hc_mult, dtype=torch.float32, device=device)\n    comb_mix = torch.empty(n, hc_mult * hc_mult, dtype=torch.float32, device=device)\n    with use_symmetric_memory(\n        get_parallel().tp_group, disabled=not is_allocation_symmetric()\n    ):\n        layer_input = torch.empty(n, hidden_size, dtype=torch.bfloat16, device=device)\n    norm_weight_bf = (\n        norm_weight.bfloat16() if norm_weight.dtype != torch.bfloat16 else norm_weight\n    )\n    if not norm_weight_bf.is_contiguous():\n        norm_weight_bf = norm_weight_bf.contiguous()\n    n_splits = _X_MHC_ROWS_SPLITS or _compute_num_split_for_mhc_pre(n, hc_hidden_size)\n    blocks = min(_X_MHC_ROWS_BLOCKS, n)\n    if not getattr(x_mhc_post_pre_rows, "seen", False):\n        x_mhc_post_pre_rows.seen = True  # proof in the engine log that the path runs\n        logging.getLogger(__name__).warning(\n            "SGLANG_X_MHC_ROWS: mHC boundary on row blocks is active "\n            "(first call: %d rows, %d blocks, %d GEMM splits)",\n            n, blocks, n_splits,\n        )\n    for k in range(blocks):\n        rows = slice(k * n // blocks, (k + 1) * n // blocks)\n        m = rows.stop - rows.start\n        mhc_post_tilelang(\n            comb[rows],\n            residual[rows],\n            post[rows],\n            layer_out[rows],\n            next_residual[rows],\n            hc_mult,\n            hidden_size,\n            num_h_blocks=1,\n        )\n        gemm_out_mul = torch.empty(\n            n_splits, m, hc_mult3, dtype=torch.float32, device=device\n        )\n        gemm_out_sqrsum = torch.empty(n_splits, m, dtype=torch.float32, device=device)\n        tf32_hc_prenorm_gemm(\n            next_residual[rows].view(m, hc_hidden_size),\n            fn,\n            gemm_out_mul,\n            gemm_out_sqrsum,\n            n_splits,\n        )\n        mhc_pre_big_fuse_with_norm_tilelang(\n            gemm_out_mul,\n            gemm_out_sqrsum,\n            hc_scale,\n            hc_base,\n            next_residual[rows],\n            post_mix[rows],\n            comb_mix[rows],\n            layer_input[rows],\n            norm_weight_bf,\n            hidden_size,\n            rms_eps,\n            hc_eps,\n            hc_eps,\n            hc_post_mult_value,\n            sinkhorn_repeat,\n            norm_eps,\n            n_splits,\n            hc_mult,\n            hc_mult3,\n            False,\n        )\n    return next_residual, layer_input, post_mix, comb_mix\n\n\ndef mhc_post(\n    x: torch.Tensor,\n    residual: torch.Tensor,\n    post_layer_mix: torch.Tensor,\n    comb_res_mix: torch.Tensor,\n) -> torch.Tensor:\n',
    ),
    (
        "srt/models/glm5_next.py",
        "        num_tokens, hidden_size = hidden_states.shape\n        if num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS:\n            return None\n        hc_mult = self.config.hc_mult\n",
        "        num_tokens, hidden_size = hidden_states.shape\n        if num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS:\n            # SGLANG_X_MHC_ROWS: hc_post + hc_pre of this boundary on row blocks\n            # (see kernels/ops/layernorm/mhc.py); None = the plain sequence.\n            from sglang.kernels.ops.layernorm.mhc import x_mhc_post_pre_rows\n\n            hc_mult = self.config.hc_mult\n            rows = x_mhc_post_pre_rows(\n                hidden_states,\n                residual.view(num_tokens, hc_mult, hidden_size),\n                h_post.view(num_tokens, hc_mult),\n                h_res.view(num_tokens, hc_mult, hc_mult),\n                self.hc_ffn_fn,\n                self.hc_ffn_scale,\n                self.hc_ffn_base,\n                self.config.rms_norm_eps,\n                self.config.hc_eps,\n                _MHC_POST_MULT_VALUE,\n                self.config.hc_sinkhorn_iters,\n                out_norm_weight,\n                out_norm_eps,\n            )\n            if rows is None:\n                return None\n            next_residual, layer_input, post, comb = rows\n            return (\n                layer_input,\n                next_residual.reshape(num_tokens, -1),\n                comb,\n                post,\n                True,\n            )\n        hc_mult = self.config.hc_mult\n",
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
        b = os.path.join(R, f) + ".before_mhcrows"
        if (
            not os.path.isfile(b)
            or md5(io.open(b, encoding="utf-8").read()) != EXP[f][0]
        ):
            print("REFUSED: backup of %s is missing or not the base file" % f)
            sys.exit(1)
    for f in todo:
        p = os.path.join(R, f)
        shutil.copyfile(p + ".before_mhcrows", p)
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
    shutil.copyfile(p, p + ".before_mhcrows")
    io.open(p, "w", encoding="utf-8").write(s)
print("patched", {f: "%s -> %s" % (EXP[f][0][:12], EXP[f][1][:12]) for f in EXP})
