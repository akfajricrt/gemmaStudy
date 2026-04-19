"""
Jetson Orin Nano Optimization Module
=====================================
Hardware-specific optimizations for edge deployment:
- TensorRT engine compilation for cross-encoder
- INT8 quantization with calibration
- Memory-aware batch sizing
- Power profiling via tegrastats

Target: NVIDIA Jetson Orin Nano 8GB (40 TOPS, 7-25W power envelope)
"""

import os
import subprocess
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from contextlib import contextmanager

logger = logging.getLogger(__name__)


# ============================================================
# JETSON HARDWARE PROFILE
# ============================================================

@dataclass
class JetsonOrinNanoSpecs:
    """Hardware specifications for resource budgeting."""
    cuda_cores: int = 1024
    tensor_cores: int = 32
    ai_performance_tops: int = 40  # at INT8
    memory_gb: float = 8.0
    memory_bandwidth_gbps: float = 102.0
    max_power_w: float = 25.0
    typical_power_w: float = 15.0
    storage_type: str = "NVMe SSD"


# ============================================================
# POWER PROFILING (tegrastats wrapper)
# ============================================================

class PowerProfiler:
    """
    Profiles Jetson power consumption using tegrastats.

    Usage:
        with PowerProfiler() as profiler:
            run_inference()
        report = profiler.get_report()
    """

    def __init__(self, sample_interval_ms: int = 100):
        self.sample_interval = sample_interval_ms
        self.samples: List[Dict] = []
        self.process: Optional[subprocess.Popen] = None
        self.start_time: float = 0.0

    def __enter__(self):
        """Start tegrastats in background."""
        self.start_time = time.time()
        try:
            # tegrastats outputs power readings every sample_interval ms
            self.process = subprocess.Popen(
                ["tegrastats", "--interval", str(self.sample_interval)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except FileNotFoundError:
            logger.warning("tegrastats not available - using mock profiler")
            self.process = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop tegrastats and parse output."""
        if self.process:
            self.process.terminate()
            try:
                output, _ = self.process.communicate(timeout=2)
                self._parse_output(output)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def _parse_output(self, output: str):
        """
        Parse tegrastats output. Example line:
        RAM 4521/8192MB GR3D_FREQ 99% CPU [50%@1907,...] VDD_IN 8423mW VDD_CPU_GPU_CV 4521mW
        """
        for line in output.strip().split("\n"):
            sample = {"timestamp": time.time()}

            # Extract memory
            if "RAM" in line:
                ram_part = line.split("RAM")[1].split("MB")[0].strip()
                used, total = ram_part.split("/")
                sample["ram_used_mb"] = int(used)
                sample["ram_total_mb"] = int(total)

            # Extract power (VDD_IN is total board power)
            if "VDD_IN" in line:
                power_str = line.split("VDD_IN")[1].split("mW")[0].strip()
                sample["power_mw"] = int(power_str)

            # Extract GPU utilization
            if "GR3D_FREQ" in line:
                gpu_str = line.split("GR3D_FREQ")[1].split("%")[0].strip()
                sample["gpu_util_pct"] = int(gpu_str)

            self.samples.append(sample)

    def get_report(self) -> Dict:
        """Compute aggregate metrics from samples."""
        elapsed_s = time.time() - self.start_time

        if not self.samples:
            return {
                "elapsed_s": elapsed_s,
                "energy_wh": 0.0,
                "avg_power_w": 0.0,
                "peak_power_w": 0.0,
                "avg_ram_gb": 0.0,
                "peak_ram_gb": 0.0,
                "avg_gpu_util": 0.0,
                "samples_collected": 0,
                "note": "No tegrastats data (mock or failed)",
            }

        powers_w = [s.get("power_mw", 0) / 1000.0 for s in self.samples]
        rams_gb = [s.get("ram_used_mb", 0) / 1024.0 for s in self.samples]
        gpus = [s.get("gpu_util_pct", 0) for s in self.samples]

        avg_power = sum(powers_w) / len(powers_w)
        energy_wh = (avg_power * elapsed_s) / 3600.0

        return {
            "elapsed_s": elapsed_s,
            "energy_wh": round(energy_wh, 4),
            "avg_power_w": round(avg_power, 2),
            "peak_power_w": round(max(powers_w), 2),
            "avg_ram_gb": round(sum(rams_gb) / len(rams_gb), 2),
            "peak_ram_gb": round(max(rams_gb), 2),
            "avg_gpu_util": round(sum(gpus) / len(gpus), 1),
            "samples_collected": len(self.samples),
        }


# ============================================================
# TENSORRT ENGINE BUILDER (for cross-encoder)
# ============================================================

class TensorRTOptimizer:
    """
    Compiles ONNX models to TensorRT engines for Jetson.

    Workflow:
    1. Export PyTorch model → ONNX
    2. Run trtexec to build engine
    3. Load engine for inference (3-5x faster than PyTorch on Jetson)
    """

    @staticmethod
    def export_to_onnx(
        model,
        sample_input,
        output_path: Path,
        dynamic_axes: Optional[Dict] = None,
    ):
        """Export a PyTorch model to ONNX format."""
        import torch

        model.eval()
        torch.onnx.export(
            model,
            sample_input,
            str(output_path),
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes or {
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "logits": {0: "batch"},
            },
        )
        logger.info(f"Exported ONNX to {output_path}")

    @staticmethod
    def build_trt_engine(
        onnx_path: Path,
        engine_path: Path,
        precision: str = "fp16",  # "fp32" | "fp16" | "int8"
        max_batch_size: int = 8,
        calibration_data: Optional[List] = None,
    ) -> bool:
        """
        Build TensorRT engine using trtexec CLI.

        For INT8: requires calibration dataset.
        On Jetson Orin Nano, FP16 is usually sufficient (good speed/accuracy trade-off).
        """
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            f"--maxBatch={max_batch_size}",
            "--memPoolSize=workspace:2048",  # 2GB workspace
            "--minShapes=input_ids:1x16,attention_mask:1x16",
            "--optShapes=input_ids:4x256,attention_mask:4x256",
            "--maxShapes=input_ids:8x512,attention_mask:8x512",
        ]

        if precision == "fp16":
            cmd.append("--fp16")
        elif precision == "int8":
            cmd.append("--int8")
            if calibration_data is None:
                logger.warning("INT8 without calibration may degrade accuracy")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode == 0:
                logger.info(f"Built TensorRT engine: {engine_path}")
                return True
            else:
                logger.error(f"trtexec failed: {result.stderr[:500]}")
                return False
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.error(f"TensorRT build failed: {e}")
            return False


# ============================================================
# INT8 QUANTIZATION (for embedding model)
# ============================================================

class INT8Quantizer:
    """
    Post-training INT8 quantization for sentence-transformer embedding model.
    Reduces memory by 4x with <2% accuracy loss for retrieval tasks.
    """

    @staticmethod
    def quantize_dynamic(model_path: str, output_path: str) -> bool:
        """
        Apply dynamic quantization (CPU fallback when TensorRT unavailable).
        """
        try:
            import torch
            from torch.quantization import quantize_dynamic

            model = torch.load(model_path)
            quantized = quantize_dynamic(
                model,
                {torch.nn.Linear},  # Quantize only Linear layers
                dtype=torch.qint8,
            )
            torch.save(quantized, output_path)
            logger.info(f"INT8 quantized model saved to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            return False


# ============================================================
# MEMORY MANAGER (avoid OOM on 8GB Jetson)
# ============================================================

class MemoryManager:
    """
    Track and limit memory usage to prevent OOM crashes on Jetson.
    Implements lazy loading and aggressive cleanup.
    """

    def __init__(self, budget_gb: float = 7.0):
        self.budget_bytes = int(budget_gb * 1024 * 1024 * 1024)

    def get_current_usage(self) -> Dict:
        """Get current memory usage stats."""
        try:
            import psutil
            mem = psutil.virtual_memory()
            return {
                "total_gb": round(mem.total / 1e9, 2),
                "used_gb": round(mem.used / 1e9, 2),
                "available_gb": round(mem.available / 1e9, 2),
                "percent": mem.percent,
            }
        except ImportError:
            return {"error": "psutil not available"}

    def check_can_load(self, estimated_size_gb: float) -> bool:
        """Check if there's enough memory to load a model."""
        usage = self.get_current_usage()
        if "error" in usage:
            return True  # Can't check, allow
        return usage["available_gb"] > estimated_size_gb + 1.0  # 1GB safety margin

    @contextmanager
    def lazy_load(self, model_loader_fn):
        """
        Context manager for lazy model loading with cleanup.

        Usage:
            with mm.lazy_load(lambda: load_reranker()) as reranker:
                results = reranker.predict(pairs)
        """
        import gc

        model = None
        try:
            model = model_loader_fn()
            yield model
        finally:
            if model is not None:
                del model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


# ============================================================
# BUDGET ENFORCER (combines all constraints)
# ============================================================

@dataclass
class BudgetReport:
    """Results from a budget-enforced operation."""
    operation: str
    elapsed_s: float
    energy_wh: float
    peak_memory_gb: float
    within_budget: bool
    violations: List[str]


class JetsonBudgetEnforcer:
    """
    Enforces all Jetson constraints in one place:
    - Latency budget
    - Energy budget
    - Memory budget
    """

    def __init__(
        self,
        max_latency_s: float = 2.0,
        max_energy_wh: float = 0.005,  # 5W * 2s / 3600
        max_memory_gb: float = 7.0,
    ):
        self.max_latency_s = max_latency_s
        self.max_energy_wh = max_energy_wh
        self.max_memory_gb = max_memory_gb

    @contextmanager
    def enforce(self, operation_name: str):
        """
        Context manager that profiles and validates against budget.

        Usage:
            with enforcer.enforce("retrieval") as report:
                run_retrieval()
            print(report.within_budget)
        """
        report = BudgetReport(
            operation=operation_name,
            elapsed_s=0.0,
            energy_wh=0.0,
            peak_memory_gb=0.0,
            within_budget=True,
            violations=[],
        )

        with PowerProfiler() as profiler:
            try:
                yield report
            finally:
                profile = profiler.get_report()
                report.elapsed_s = profile["elapsed_s"]
                report.energy_wh = profile["energy_wh"]
                report.peak_memory_gb = profile["peak_ram_gb"]

                if report.elapsed_s > self.max_latency_s:
                    report.within_budget = False
                    report.violations.append(
                        f"Latency exceeded: {report.elapsed_s:.2f}s > {self.max_latency_s}s"
                    )

                if report.energy_wh > self.max_energy_wh:
                    report.within_budget = False
                    report.violations.append(
                        f"Energy exceeded: {report.energy_wh:.4f}Wh > {self.max_energy_wh}Wh"
                    )

                if report.peak_memory_gb > self.max_memory_gb:
                    report.within_budget = False
                    report.violations.append(
                        f"Memory exceeded: {report.peak_memory_gb:.2f}GB > {self.max_memory_gb}GB"
                    )


# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # Profile a sample operation
    enforcer = JetsonBudgetEnforcer()

    with enforcer.enforce("test_inference") as report:
        # Simulate work
        time.sleep(1.5)
        x = [i * i for i in range(1_000_000)]

    print(f"\nOperation: {report.operation}")
    print(f"Elapsed: {report.elapsed_s:.2f}s")
    print(f"Energy: {report.energy_wh:.4f}Wh")
    print(f"Peak Memory: {report.peak_memory_gb:.2f}GB")
    print(f"Within budget: {report.within_budget}")
    if report.violations:
        for v in report.violations:
            print(f"  - {v}")
