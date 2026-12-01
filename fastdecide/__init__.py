"""Laya typed decisions, fast: a CPU-first runtime, benchmark harness, and fine-tuning loop.

The heavy lifting (checkpoint loading, tokenisation, sequence layout) stays in the published
`laya` package; this project adds what deployment and iteration actually need:

* :mod:`fastdecide.engine`   -- engines with the knobs that matter on CPU (dtype, thread count,
  dynamic int8 quantisation) behind one `predict()` interface
* :mod:`fastdecide.cloud`    -- the same typed-question contract backed by Qianwen's
  ``decision-model-preview`` (stdlib only, so cloud-only deployments need no torch)
* :mod:`fastdecide.metrics`  -- accuracy / soft accuracy / Brier / ECE / score MAE, computed the
  way the upstream benchmark reports them
* :mod:`fastdecide.bench`    -- one run that reports accuracy, peak memory, CPU utilisation and
  latency together, because optimising one of them in isolation is how you fool yourself
* :mod:`fastdecide.finetune` -- the simplified fine-tuning loop over feedback data
"""

__version__ = "0.1.0"

from .cloud import CloudDecisionEngine, CloudDecisionError  # noqa: F401
from .metrics import score_decisions  # noqa: F401

_ENGINE_IMPORT_ERROR: Exception | None = None


def available_engines():
    """All backends available in this environment (cloud is stdlib-only).

    ``laya``/``torch`` are probed before importing the local engine, so simply
    importing this package for a cloud-only server never pulls in torch.
    """
    global _ENGINE_IMPORT_ERROR
    import importlib.util

    if importlib.util.find_spec("laya") is None or importlib.util.find_spec("torch") is None:
        return ["cloud"]
    try:
        from .engine import available_engines as _local_engines
    except ImportError as exc:  # a broken optional install is not a hard package failure
        _ENGINE_IMPORT_ERROR = exc
        return ["cloud"]
    return ["cloud"] + list(_local_engines())


def __getattr__(name: str):
    """Load the local engine lazily so cloud deployments do not need torch."""
    if name == "TorchEngine":
        try:
            from .engine import TorchEngine
        except ImportError as exc:
            raise ImportError(
                "TorchEngine needs the local runtime dependencies (torch + laya); "
                "use CloudDecisionEngine for a cloud-only deployment"
            ) from exc
        return TorchEngine
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


__all__ = [
    "TorchEngine",
    "CloudDecisionEngine",
    "CloudDecisionError",
    "available_engines",
    "score_decisions",
    "__version__",
]
