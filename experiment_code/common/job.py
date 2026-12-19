"""Local output writer. Set STUDIO_JOB_DIR to a new run directory."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_default) + "\n")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


class Job:
    """Output directory, progress, metrics log and final decision for one queued job."""

    def __init__(self, name: str, config: dict | None = None):
        scratch = Path("runs") / name
        self.dir = Path(os.environ.get("STUDIO_JOB_DIR", scratch))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.queued = "STUDIO_JOB_DIR" in os.environ
        self.config = config or {}
        self._last_progress = 0.0
        self.started = time.time()
        try:
            import mlx.core as mx
            mx.set_cache_limit(int(float(os.environ.get("PROGRAM_MLX_CACHE_GB", "16")) * 1e9))
        except Exception:  # noqa: BLE001
            pass
    def log(self, *parts) -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}]", *parts, flush=True)

    def progress(self, arm: str, step: int, target: int, tokens_per_second: float = 0.0, force=False, **extra) -> None:
        now = time.time()
        if not force and now - self._last_progress < 20:
            return
        self._last_progress = now
        write_json(self.dir / "progress.json", dict(arm=arm, step=int(step), target=int(target),
                                                   tokens_per_second=float(tokens_per_second), **extra))

    def metrics(self, record: dict, name: str = "metrics.jsonl") -> None:
        record = {"time": round(time.time() - self.started, 1), **record}
        with (self.dir / name).open("a") as f:
            f.write(json.dumps(record, default=_default) + "\n")

    def read_metrics(self, name: str = "metrics.jsonl") -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def save(self, name: str, data) -> Path:
        write_json(self.dir / name, data)
        return self.dir / name

    def load(self, name: str, default=None):
        return read_json(self.dir / name, default)

    def finish(self, decision: str, **report) -> None:
        try:
            import mlx.core as mx
            report.setdefault("peak_memory_gb", round(mx.get_peak_memory() / 1e9, 1))
        except Exception:  # noqa: BLE001
            pass
        report = dict(decision=decision, job=self.name, hours=round((time.time() - self.started) / 3600, 3), **report)
        write_json(self.dir / "result.json", report)
        self.log("decision:", decision)
