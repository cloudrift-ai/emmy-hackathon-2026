"""The hidden evaluation set, released after the event.

Same categories as the open set, different shapes and ops. Regenerate with:
    python tools/generate.py tools/expressions_hidden.py --emmy <emmy> --out problems/hidden
"""

import numpy as np

# The category-2 schedule, as in the open set: one block of cooperating threads, no cross-block split.
REDUCE_KNOBS = "WORK=t128,REDUCE=coop"


def _softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


OPEN = [  # name kept so generate.py loads it unchanged
    # pointwise
    dict(id="h_p1_sub", code="torch.randn(512) - torch.randn(512)",
         ref=lambda a, b: [a - b], rtol=0, atol=0),
    dict(id="h_p2_abs_scale", code="torch.abs(torch.randn(2048)) * 0.5",
         ref=lambda x: [np.abs(x) * np.float32(0.5)], rtol=1e-6, atol=1e-6),
    dict(id="h_p3_sigmoid", code="torch.sigmoid(torch.randn(1024))",
         ref=lambda x: [(1 / (1 + np.exp(-x.astype(np.float64)))).astype(np.float32)],
         rtol=1e-5, atol=1e-6),
    # reductions
    dict(id="h_r1_sum_4096", code="torch.randn(4096).sum()",
         ref=lambda x: [x.astype(np.float64).sum().astype(np.float32)], rtol=1e-4, atol=1e-4, knobs=REDUCE_KNOBS),
    dict(id="h_r2_row_mean", code="torch.randn(32, 1024).mean(-1)",
         ref=lambda x: [x.astype(np.float64).mean(-1).astype(np.float32)], rtol=1e-4, atol=1e-4, knobs=REDUCE_KNOBS),
    dict(id="h_r3_sq_sum", code="x = torch.randn(16384); (x * x).sum()",
         ref=lambda x: [(x.astype(np.float64) ** 2).sum().astype(np.float32)], rtol=1e-3, atol=1e-3, knobs=REDUCE_KNOBS),
    # matmul
    dict(id="h_m1_matmul_256", code="torch.randn(256, 256) @ torch.randn(256, 256)",
         ref=lambda a, b: [(a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)],
         rtol=1e-3, atol=1e-3),
    dict(id="h_m2_matmul_tall", code="torch.randn(1024, 64) @ torch.randn(64, 128)",
         ref=lambda a, b: [(a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)],
         rtol=1e-3, atol=1e-3),
    # fused
    dict(id="h_f1_layerscale", code="x = torch.randn(32, 512); w = torch.randn(512); "
         "x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w",
         ref=lambda x, w: [(x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-6)
                            * w).astype(np.float32)], rtol=1e-3, atol=1e-4),
    dict(id="h_f2_softmax_512", code="torch.softmax(torch.randn(32, 512), dim=-1)",
         ref=lambda x: [_softmax(x.astype(np.float64)).astype(np.float32)], rtol=1e-3, atol=1e-5),
    # attention-like
    dict(id="h_a1_attention_96", code="q = torch.randn(96, 48); kt = torch.randn(48, 96); "
         "v = torch.randn(96, 48); torch.softmax(q @ kt / 6.928203, dim=-1) @ v",
         ref=lambda q, kt, v: [(_softmax((q.astype(np.float64) @ kt.astype(np.float64)) / 6.928203)
                                @ v.astype(np.float64)).astype(np.float32)], rtol=1e-3, atol=1e-4),
]
