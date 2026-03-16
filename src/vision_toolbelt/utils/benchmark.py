"""Model benchmarking utilities - FLOPs, parameters, inference time."""

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis, flop_count_table, parameter_count


@dataclass
class ModelProfile:
    """Model profiling results."""

    total_params: int
    trainable_params: int
    total_flops: int
    inference_time_ms: float
    throughput_fps: float
    memory_mb: float

    def __str__(self) -> str:
        return (
            f"Model Profile:\n"
            f"  Parameters: {self.total_params:,} ({self.total_params / 1e6:.2f}M)\n"
            f"  Trainable:  {self.trainable_params:,} ({self.trainable_params / 1e6:.2f}M)\n"
            f"  FLOPs:      {self.total_flops:,} ({self.total_flops / 1e9:.2f}G)\n"
            f"  Inference:  {self.inference_time_ms:.2f}ms\n"
            f"  Throughput: {self.throughput_fps:.1f} FPS\n"
            f"  Memory:     {self.memory_mb:.1f}MB"
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            "params_total": self.total_params,
            "params_trainable": self.trainable_params,
            "params_millions": self.total_params / 1e6,
            "flops_total": self.total_flops,
            "flops_giga": self.total_flops / 1e9,
            "inference_ms": self.inference_time_ms,
            "throughput_fps": self.throughput_fps,
            "memory_mb": self.memory_mb,
        }


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count model parameters.

    Args:
        model: PyTorch model
        trainable_only: Count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def count_flops(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str | torch.device = "cpu",
) -> int:
    """Count FLOPs for a forward pass.

    Args:
        model: PyTorch model
        input_size: Input tensor size (batch, channels, height, width)
        device: Device to run on

    Returns:
        Total FLOPs
    """
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(input_size, device=device)

    with torch.no_grad():
        flops = FlopCountAnalysis(model, dummy_input)
        total_flops = flops.total()

    return total_flops


def benchmark_inference(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str | torch.device = "cuda",
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> tuple[float, float]:
    """Benchmark inference time.

    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run on
        warmup_runs: Number of warmup iterations
        benchmark_runs: Number of benchmark iterations

    Returns:
        Tuple of (avg_time_ms, throughput_fps)
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)

    # Sync before timing
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(dummy_input)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms

    avg_time_ms = sum(times) / len(times)
    throughput_fps = 1000 / avg_time_ms * input_size[0]  # Account for batch size

    return avg_time_ms, throughput_fps


def get_memory_usage(model: nn.Module, device: str | torch.device = "cuda") -> float:
    """Get model memory usage in MB.

    Args:
        model: PyTorch model
        device: Device

    Returns:
        Memory usage in MB
    """
    device = torch.device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        model = model.to(device)
        torch.cuda.synchronize()
        memory_bytes = torch.cuda.max_memory_allocated()
        return memory_bytes / 1024 / 1024
    else:
        # Estimate from parameters for CPU
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / 1024 / 1024


def profile_model(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str | torch.device = "cuda",
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> ModelProfile:
    """Full model profiling - parameters, FLOPs, inference time.

    Args:
        model: PyTorch model
        input_size: Input tensor size (batch, channels, height, width)
        device: Device to run on
        warmup_runs: Warmup iterations for timing
        benchmark_runs: Benchmark iterations for timing

    Returns:
        ModelProfile with all metrics

    Example:
        >>> from vision_toolbelt.utils import profile_model
        >>> profile = profile_model(model, input_size=(1, 3, 224, 224))
        >>> print(profile)
    """
    device = torch.device(device)

    # Parameters
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    # FLOPs (always on CPU for accuracy)
    total_flops = count_flops(model, input_size, device="cpu")

    # Inference time
    inference_time_ms, throughput_fps = benchmark_inference(
        model,
        input_size,
        device=device,
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
    )

    # Memory
    memory_mb = get_memory_usage(model, device)

    return ModelProfile(
        total_params=total_params,
        trainable_params=trainable_params,
        total_flops=total_flops,
        inference_time_ms=inference_time_ms,
        throughput_fps=throughput_fps,
        memory_mb=memory_mb,
    )


def print_flops_table(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> str:
    """Print detailed FLOPs breakdown by layer.

    Args:
        model: PyTorch model
        input_size: Input tensor size

    Returns:
        Formatted table string
    """
    model.eval()
    dummy_input = torch.randn(input_size)

    with torch.no_grad():
        flops = FlopCountAnalysis(model, dummy_input)
        table = flop_count_table(flops)

    return table

