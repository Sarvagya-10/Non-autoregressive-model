"""Experiment tracking: ids, git provenance, peak RSS, result files.

Every experiment writes to experiments/results/<exp_id>/:
  config.json   resolved config (copied, never edited by hand)
  metrics.jsonl one JSON object per logged step
  summary.json  final metrics + provenance (git commit, dirty flag, environment)
Reports are generated from these files only.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import psutil


def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


class PeakRSS:
    """Samples this process's RSS in a background thread (every 0.2 s)."""

    def __init__(self, interval: float = 0.2):
        self.proc, self.interval, self.peak = psutil.Process(), interval, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.peak = self.proc.memory_info().rss
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)

    @property
    def peak_mb(self) -> float:
        return round(self.peak / 2**20, 1)


class RunDir:
    def __init__(self, exp_id: str, root: str = "experiments/results"):
        self.path = Path(root) / exp_id
        self.path.mkdir(parents=True, exist_ok=True)
        self._metrics = open(self.path / "metrics.jsonl", "w", encoding="utf-8")

    def write_json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")

    def log(self, row: dict) -> None:
        self._metrics.write(json.dumps(row, default=float) + "\n")
        self._metrics.flush()

    def close(self) -> None:
        self._metrics.close()
