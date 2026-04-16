"""
Evaluation metrics for Tiny GENIE Knowledge Distillation.

Metrics:
- MSE: Pixel-level reconstruction error
- SSIM: Structural similarity index
- Inference Speed: Frames per second
- Parameter count: Model compression ratio
"""

import torch
import torch.nn.functional as F
import time
import numpy as np
from typing import Dict, Tuple


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Mean Squared Error between predicted and target frames.
    
    Args:
        pred: Predicted frames (B, 3, H, W) in [0, 1]
        target: Target frames (B, 3, H, W) in [0, 1]
    
    Returns:
        MSE value (scalar)
    """
    return F.mse_loss(pred, target).item()


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """
    Structural Similarity Index (SSIM) - perceptual quality metric.
    
    Higher is better. Range: [-1, 1], typically [0, 1] for normalized images.
    
    Args:
        pred: Predicted frames (B, C, H, W)
        target: Target frames (B, C, H, W)
        window_size: Gaussian window size
        sigma: Gaussian sigma
    
    Returns:
        SSIM value (scalar, averaged over batch and channels)
    """
    # Convert to numpy if needed
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().detach().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().detach().numpy()
    
    # Ensure in [0, 1] range
    pred = np.clip(pred, 0, 1)
    target = np.clip(target, 0, 1)
    
    # Simple SSIM implementation
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # Mean
    mu1 = np.mean(pred, axis=(2, 3), keepdims=True)
    mu2 = np.mean(target, axis=(2, 3), keepdims=True)
    
    # Variance
    sigma1_sq = np.var(pred, axis=(2, 3), keepdims=True)
    sigma2_sq = np.var(target, axis=(2, 3), keepdims=True)
    sigma12 = np.mean((pred - mu1) * (target - mu2), axis=(2, 3), keepdims=True)
    
    # SSIM
    num = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denom = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)
    
    ssim = num / denom
    
    return float(np.mean(ssim))


def count_parameters(model: torch.nn.Module) -> Tuple[int, str]:
    """
    Count total parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        (total_params, formatted_string)
    """
    total = sum(p.numel() for p in model.parameters())
    
    if total >= 1e9:
        formatted = f"{total / 1e9:.2f}B"
    elif total >= 1e6:
        formatted = f"{total / 1e6:.2f}M"
    elif total >= 1e3:
        formatted = f"{total / 1e3:.2f}K"
    else:
        formatted = str(total)
    
    return total, formatted


def measure_inference_speed(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    num_iterations: int = 100,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Measure model inference speed (frames per second).
    
    Args:
        model: PyTorch model
        input_tensor: Sample input (same shape as training input)
        num_iterations: Number of forward passes for timing
        device: Device to measure on
    
    Returns:
        dict with:
            - 'fps': Frames per second
            - 'ms_per_frame': Milliseconds per frame
            - 'batch_size': Batch size
    """
    model = model.to(device)
    model.eval()
    input_tensor = input_tensor.to(device)
    
    batch_size = input_tensor.shape[0]
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_tensor)
    
    # Measure
    torch.cuda.synchronize(device) if device == "cuda" else None
    start = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(input_tensor)
    
    torch.cuda.synchronize(device) if device == "cuda" else None
    end = time.time()
    
    total_time = end - start
    total_frames = num_iterations * batch_size
    fps = total_frames / total_time
    ms_per_frame = (total_time / total_frames) * 1000
    
    return {
        "fps": fps,
        "ms_per_frame": ms_per_frame,
        "batch_size": batch_size,
        "total_frames": total_frames,
        "total_time": total_time,
    }


def compute_compression_metrics(
    teacher_params: int,
    student_params: int,
    teacher_fps: float,
    student_fps: float,
) -> Dict[str, float]:
    """
    Compute compression metrics comparing teacher and student.
    
    Args:
        teacher_params: Number of parameters in teacher
        student_params: Number of parameters in student
        teacher_fps: Inference speed of teacher
        student_fps: Inference speed of student
    
    Returns:
        dict with compression ratios and speedup
    """
    compression_ratio = teacher_params / student_params
    speedup = student_fps / teacher_fps if teacher_fps > 0 else 0
    
    return {
        "compression_ratio": compression_ratio,
        "speedup": speedup,
        "param_reduction": (1 - student_params / teacher_params) * 100,
    }


class MetricsTracker:
    """
    Tracks metrics during training/evaluation.
    """
    
    def __init__(self):
        self.metrics = {}
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
    
    def update(self, name: str, value: float):
        """Update a metric value."""
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)
    
    def get_mean(self, name: str) -> float:
        """Get mean of a metric."""
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return 0.0
        return np.mean(self.metrics[name])
    
    def get_all_means(self) -> Dict[str, float]:
        """Get means of all metrics."""
        return {name: self.get_mean(name) for name in self.metrics}
    
    def __str__(self) -> str:
        """String representation."""
        means = self.get_all_means()
        lines = [f"{name}: {value:.4f}" for name, value in means.items()]
        return "\n".join(lines)


class ComparisonReport:
    """
    Generates a comparison report between teacher and student models.
    """
    
    def __init__(self, name: str = "Teacher vs Student"):
        self.name = name
        self.teacher_metrics = {}
        self.student_metrics = {}
    
    def add_teacher_metrics(self, metrics: Dict[str, float]):
        """Add teacher metrics."""
        self.teacher_metrics.update(metrics)
    
    def add_student_metrics(self, metrics: Dict[str, float]):
        """Add student metrics."""
        self.student_metrics.update(metrics)
    
    def get_comparison(self) -> Dict[str, Dict[str, float]]:
        """Get side-by-side comparison."""
        comparison = {}
        
        # Combine all metric names
        all_metrics = set(self.teacher_metrics.keys()) | set(self.student_metrics.keys())
        
        for metric in sorted(all_metrics):
            teacher_val = self.teacher_metrics.get(metric, None)
            student_val = self.student_metrics.get(metric, None)
            
            comparison[metric] = {
                "teacher": teacher_val,
                "student": student_val,
                "delta": (student_val - teacher_val) if (teacher_val is not None and student_val is not None) else None,
                "delta_pct": ((student_val - teacher_val) / abs(teacher_val) * 100) if (teacher_val is not None and student_val is not None and teacher_val != 0) else None,
            }
        
        return comparison
    
    def print_report(self):
        """Print formatted comparison report."""
        print(f"\n{'='*80}")
        print(f"  {self.name} Comparison Report")
        print(f"{'='*80}")
        
        comparison = self.get_comparison()
        
        print(f"\n{'Metric':<30} {'Teacher':>15} {'Student':>15} {'Δ':>12} {'Δ%':>8}")
        print(f"{'-'*80}")
        
        for metric, values in comparison.items():
            teacher = values["teacher"]
            student = values["student"]
            delta = values["delta"]
            delta_pct = values["delta_pct"]
            
            teacher_str = f"{teacher:.4f}" if teacher is not None else "N/A"
            student_str = f"{student:.4f}" if student is not None else "N/A"
            delta_str = f"{delta:+.4f}" if delta is not None else "N/A"
            delta_pct_str = f"{delta_pct:+.1f}%" if delta_pct is not None else "N/A"
            
            print(f"{metric:<30} {teacher_str:>15} {student_str:>15} {delta_str:>12} {delta_pct_str:>8}")
        
        print(f"{'='*80}\n")


# Quick test
if __name__ == "__main__":
    print("Testing Metrics...")
    
    # Test MSE
    print("\n1. MSE Metric")
    pred = torch.randn(4, 3, 64, 64).clamp(0, 1)
    target = torch.randn(4, 3, 64, 64).clamp(0, 1)
    mse = compute_mse(pred, target)
    print(f"  MSE: {mse:.4f}")
    
    # Test SSIM
    print("\n2. SSIM Metric")
    ssim = compute_ssim(pred, target)
    print(f"  SSIM: {ssim:.4f}")
    
    # Test parameter counting
    print("\n3. Parameter Counting")
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3),
        torch.nn.ReLU(),
        torch.nn.Conv2d(64, 3, 3),
    )
    total, formatted = count_parameters(model)
    print(f"  Total params: {formatted} ({total})")
    
    # Test compression metrics
    print("\n4. Compression Metrics")
    metrics = compute_compression_metrics(
        teacher_params=6_920_000,
        student_params=1_730_000,
        teacher_fps=100,
        student_fps=250,
    )
    for key, val in metrics.items():
        print(f"  {key}: {val:.2f}")
    
    print("\nMetrics ready! ✅")
