"""Laya typed decisions, fast: a CPU-first runtime, benchmark harness, and fine-tuning loop.

The heavy lifting (checkpoint loading, tokenisation, sequence layout) stays in the published
`laya` package; this project adds what deployment and iteration actually need:

* :mod:`fastdecide.engine`   -- engines with the knobs that matter on CPU (dtype, thread count,
  dynamic int8 quantisation) behind one `predict()` interface
* :mod:`fastdecide.metrics`  -- accuracy / soft accuracy / Brier / ECE / score MAE, computed the
  way the upstream benchmark reports them
* :mod:`fastdecide.bench`    -- one run that reports accuracy, peak memory, CPU utilisation and
  latency together, because optimising one of them in isolation is how you fool yourself
* :mod:`fastdecide.finetune` -- the simplified fine-tuning loop over feedback data
"""

__version__ = "0.1.0"

from .engine import TorchEngine, available_engines  # noqa: F401
from .metrics import score_decisions  # noqa: F401

__all__ = ["TorchEngine", "available_engines", "score_decisions", "__version__"]
