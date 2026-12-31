# Core/Evaluation/DynamicBench/system_overhead_profiler.py
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None


class SystemOverheadProfiler:
    @staticmethod
    def paper_peak_sampler(interval=0.02):
        from Core.Evaluation.DynamicBench.paper_eval import PeakRSS
        return PeakRSS(interval=interval)

    """
    Minimal system-overhead profiler for HHS-RAG / D-HHSRAG.

    Design goals:
      - no dependency on retrieval/answering behavior;
      - optional psutil / CUDA support;
      - safe to use in CPU-only environments;
      - emits paper-facing fields for efficiency tables.
    """

    def __init__(self) -> None:
        self.timing: Dict[str, float] = {}
        self.memory: Dict[str, float] = {}
        self.size: Dict[str, int] = {}
        self.notes: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # memory helpers
    # ------------------------------------------------------------------
    def _rss_mb(self) -> float:
        if psutil is None:
            return 0.0
        try:
            return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 ** 2)
        except Exception:
            return 0.0

    def _cuda_allocated_mb(self) -> float:
        if torch is None:
            return 0.0
        try:
            if not torch.cuda.is_available():
                return 0.0
            return float(torch.cuda.memory_allocated()) / (1024.0 ** 2)
        except Exception:
            return 0.0

    def _cuda_peak_mb(self) -> float:
        if torch is None:
            return 0.0
        try:
            if not torch.cuda.is_available():
                return 0.0
            return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
        except Exception:
            return 0.0

    def reset_cuda_peak(self) -> None:
        if torch is None:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # timing API
    # ------------------------------------------------------------------
    def begin(self, label: str = "block") -> Dict[str, Any]:
        self.reset_cuda_peak()
        return {
            "label": str(label or "block"),
            "t0": time.perf_counter(),
            "rss0_mb": self._rss_mb(),
            "cuda0_mb": self._cuda_allocated_mb(),
        }

    def end(
        self,
        token: Optional[Dict[str, Any]],
        *,
        timing_key: Optional[str] = None,
        memory_prefix: Optional[str] = None,
    ) -> Dict[str, float]:
        token = dict(token or {})
        label = str(token.get("label", "block") or "block")
        t0 = float(token.get("t0", time.perf_counter()) or time.perf_counter())
        rss0 = float(token.get("rss0_mb", 0.0) or 0.0)
        cuda0 = float(token.get("cuda0_mb", 0.0) or 0.0)

        elapsed = max(0.0, time.perf_counter() - t0)
        rss1 = self._rss_mb()
        cuda1 = self._cuda_allocated_mb()
        cuda_peak = self._cuda_peak_mb()

        out = {
            "elapsed_sec": round(elapsed, 6),
            "rss_start_mb": round(rss0, 6),
            "rss_end_mb": round(rss1, 6),
            "rss_delta_mb": round(rss1 - rss0, 6),
            "cuda_start_mb": round(cuda0, 6),
            "cuda_end_mb": round(cuda1, 6),
            "cuda_delta_mb": round(cuda1 - cuda0, 6),
            "cuda_peak_memory_mb": round(cuda_peak, 6),
        }

        if timing_key:
            self.timing[str(timing_key)] = out["elapsed_sec"]
        else:
            self.timing[f"{label}_time_sec"] = out["elapsed_sec"]

        prefix = str(memory_prefix or label)
        self.memory[f"{prefix}_rss_start_mb"] = out["rss_start_mb"]
        self.memory[f"{prefix}_rss_end_mb"] = out["rss_end_mb"]
        self.memory[f"{prefix}_rss_delta_mb"] = out["rss_delta_mb"]
        self.memory[f"{prefix}_cuda_peak_memory_mb"] = out["cuda_peak_memory_mb"]
        return out

    @contextmanager
    def time_block(self, label: str):
        token = self.begin(label)
        try:
            yield token
        finally:
            self.end(token, timing_key=f"{label}_time_sec", memory_prefix=label)

    # ------------------------------------------------------------------
    # graph-size API
    # ------------------------------------------------------------------
    @staticmethod
    def _incidence_nnz(inc: Any) -> int:
        try:
            if inc is None:
                return 0
            shape = tuple(getattr(inc, "shape", ()) or ())
            if len(shape) == 2:
                # supports both [2, E] and [E, 2]
                return int(shape[1] if shape[0] == 2 else shape[0])
            numel = getattr(inc, "numel", None)
            if callable(numel):
                return int(numel())
            return int(len(inc))
        except Exception:
            return 0

    def update_hypergraph_size(
        self,
        hg: Any,
        *,
        num_chunks: Optional[int] = None,
        num_entities: Optional[int] = None,
    ) -> Dict[str, int]:
        micro_nnz = self._incidence_nnz(getattr(hg, "micro_incidence", None))
        macro_nnz = self._incidence_nnz(getattr(hg, "macro_incidence", None))
        node_ids = getattr(hg, "node_ids", []) or []
        theme_hyperedges = getattr(hg, "theme_hyperedges", {}) or {}

        out = {
            "num_chunks": int(num_chunks if num_chunks is not None else len(getattr(hg, "chunk_to_entities", {}) or {})),
            "num_entities": int(num_entities if num_entities is not None else len(node_ids)),
            "num_micro_hyperedges": int(getattr(hg, "num_micro_he", 0) or 0),
            "num_macro_hyperedges": int(getattr(hg, "num_macro_he", 0) or 0),
            "num_theme_hyperedges": int(len(theme_hyperedges)),
            "num_micro_incidence_edges": int(micro_nnz),
            "num_macro_incidence_edges": int(macro_nnz),
            "num_incidence_edges": int(micro_nnz + macro_nnz),
        }
        self.size.update(out)
        self.size["hypergraph_size_v_em_eM"] = f"{out['num_entities']}/{out['num_micro_hyperedges']}/{out['num_macro_hyperedges']}"
        return out

    def to_dict(self) -> Dict[str, Any]:
        # paper-facing aliases are exposed at top level for easy reporter access.
        profile: Dict[str, Any] = {
            "timing": dict(self.timing),
            "memory": dict(self.memory),
            "size": dict(self.size),
            "notes": dict(self.notes),
        }
        profile.update(self.size)
        profile.update(self.timing)
        profile["rss_memory_delta_mb"] = self.memory.get(
            "static_build_rss_delta_mb",
            self.memory.get("hypergraph_build_rss_delta_mb", 0.0),
        )
        profile["cuda_peak_memory_mb"] = max(
            float(self.memory.get("static_build_cuda_peak_memory_mb", 0.0) or 0.0),
            float(self.memory.get("hypergraph_build_cuda_peak_memory_mb", 0.0) or 0.0),
            float(self.memory.get("hhgcl_train_cuda_peak_memory_mb", 0.0) or 0.0),
        )
        return profile
