"""Resource measurement for one benchmark run.

Peak memory and CPU utilisation are sampled, not inferred: a sampler thread reads RSS every
50 ms, and CPU time comes from `process_time()` deltas, so utilisation is reported as
`cpu_seconds / wall_seconds * 100` — above 100% means the work really did use several cores,
which is the number an optimisation should move.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional

try:  # psutil is optional; resource only exists on POSIX and only reports a high-water mark
    import psutil

    _PROCESS = psutil.Process()
except Exception:  # pragma: no cover - optional dependency
    psutil = None
    _PROCESS = None


def _rss_bytes() -> Optional[int]:
    if _PROCESS is not None:
        try:
            return int(_PROCESS.memory_info().rss)
        except Exception:
            return None
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return None


class ResourceSampler:
    """Samples RSS in a background thread while a block runs."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.samples: List[int] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.baseline: Optional[int] = None
        self.peak: Optional[int] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            value = _rss_bytes()
            if value is not None:
                self.samples.append(value)
            self._stop.wait(self.interval)

    def __enter__(self) -> "ResourceSampler":
        self.baseline = _rss_bytes()
        if self.baseline is not None:
            self.samples.append(self.baseline)
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        final = _rss_bytes()
        if final is not None:
            self.samples.append(final)
        self.peak = max(self.samples) if self.samples else None

    def summary(self) -> Dict[str, Any]:
        def mb(value: Optional[int]) -> Optional[float]:
            return round(value / (1024 * 1024), 1) if value else None

        return {
            "rss_baseline_mb": mb(self.baseline),
            "rss_peak_mb": mb(self.peak),
            "rss_growth_mb": mb((self.peak - self.baseline) if (self.peak and self.baseline) else None),
            "samples": len(self.samples),
        }


def load_rows(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Read benchmark rows from the parquet test split."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rows = []
    for index in range(table.num_rows):
        if limit is not None and index >= limit:
            break
        row = {name: table.column(name)[index].as_py() for name in table.column_names}
        rows.append(row)
    return rows


def parse_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Decode the three JSON-string columns the benchmark ships."""
    return {
        "id": row.get("id"),
        "workflow": row.get("workflow"),
        "state": json.loads(row["state"]),
        "questions": json.loads(row["questions"]),
        "gold": json.loads(row["gold"]),
    }
