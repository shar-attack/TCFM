import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """更为鲁棒的Charbonnier loss (平滑 L1)."""
    return torch.mean(torch.sqrt(x * x + eps * eps))


def gaussian_blur2d(x: torch.Tensor, kernel_size: int = 5, sigma: float = 1.5) -> torch.Tensor:
    """Apply 2D Gaussian blur to input tensor.
    
    Args:
        x: (B, C, H, W) input tensor
        kernel_size: size of Gaussian kernel (default: 5)
        sigma: standard deviation of Gaussian kernel (default: 1.5)
    
    Returns:
        Blurred tensor with same shape as input
    """
    # Create 1D Gaussian kernel
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    
    # Create 2D kernel from outer product
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    kernel_2d = kernel_2d / kernel_2d.sum()
    
    # Reshape for conv2d: (out_channels, in_channels, H, W)
    C = x.shape[1]
    kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(C, 1, 1, 1)
    
    # Apply convolution with padding to preserve size
    padding = kernel_size // 2
    blurred = F.conv2d(x, kernel, padding=padding, groups=C)
    
    return blurred


def get_x0(sparse: torch.Tensor, kernel_size: int = 5, sigma: float = 1.5) -> torch.Tensor:
    """Generate initial state x0 by Gaussian blurring sparse measurements.
    
    Instead of random noise, use a smoothed version of sparse observations
    to provide a better starting point for the flow matching process.
    
    Args:
        sparse: (B, C, H, W) sparse measurements (non-zero at sensor locations)
        kernel_size: size of Gaussian kernel (default: 5)
        sigma: standard deviation for Gaussian blur (default: 1.5)
    
    Returns:
        x0: (B, C, H, W) blurred sparse measurements as initial state
    """
    x0 = gaussian_blur2d(sparse, kernel_size=kernel_size, sigma=sigma)
    return x0


def straight_path(x0, x1, t):
    return (1 - t) * x0 + t * x1

def straight_velocity(x0, x1):
    return x1 - x0

class CFMMin(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, target, sparse, sensor_mask):
        B = target.size(0)
        device = target.device

        # 1. 构造标准正态分布起点 x0 (Standard Gaussian Noise)
        # 相比于 sparse 或 blurred sparse，使用噪声作为起点能提供持续的信号激励，
        # 并防止模型在 t 较小时因输入全 0 而无法学习的问题。
        # 这是 Conditional Flow Matching 的标准做法。
        x0 = torch.randn_like(target)
        
        # 2. 随机采样时间步 t ∈ [0, 1]
        t = torch.rand(B, device=device)
        
        # 3. 构造插值路径 x_t
        x_t = straight_path(x0, target, t.view(B,1,1,1))

        # 4. Condition: concatenate sparse observations and sensor mask (inpainting indicator)
        spatial_cond = torch.cat([sparse, sensor_mask], dim=1)  # (B, 2, H, W)

        # 5. 预测速度场
        # 模型现在的任务是：根据 sparse 条件，指导 noise (x0) 变形成 target (x1)
        v_pred = self.net(x_t, t, spatial_cond)
        
        # 目标速度场 v_star = target - x0
        v_star = straight_velocity(x0, target)

        # 核心修改：计算全图 Loss，而不仅仅是缺失区域
        # 虽然推理时我们只保留缺失区域的预测，但在训练时，
        # 让网络学习预测传感器位置的正确速度场有助于稳定卷积核特征，
        # 并提供更强的梯度信号（因为传感器区域的 Ground Truth 是非常确定的）。
        # masked_error = (v_pred - v_star) * (1 - sensor_mask) 
        error = v_pred - v_star
        cfm_loss = charbonnier_loss(error) # Global Loss

        total = cfm_loss
        return total, {
            "cfm": cfm_loss.item(),
            "sparse": 0.0,
            "total": total.item()
        }

def euler_sampler_min(net: nn.Module, x0: torch.Tensor, sparse: torch.Tensor, sensor_mask: torch.Tensor, steps: int = 50):
    """
    Euler ODE sampler adapted for masked inpainting.
    
    Args:
        x0: Ignored (we generate noise internally)
        sparse: 稀疏观测 
        sensor_mask: 掩码 
    """
    # Start from Standard Gaussian Noise
    # 必须与训练时 x0 分布保持一致
    initial_noise = torch.randn_like(sparse)
    x = initial_noise.clone()
    
    B = x.size(0)
    dt = 1.0 / steps
    spatial_cond = torch.cat([sparse, sensor_mask], dim=1)  # (B, 2, H, W)
    
    for s in range(steps):
        # Current time t (scalar for batch)
        curr_t = s * dt
        t = torch.full((B,), curr_t, device=x.device, dtype=x.dtype)
        
        v = net(x, t, spatial_cond)
        x = x + dt * v
        
        # Correct "Guided" Inpainting Step:
        # 我们不能直接把传感器位置替换成 target (即 sparse)，因为这破坏了 OT 路径。
        # 训练时，模型看到的是 x_t = (1-t)*x0 + t*x1。
        # 在推理时，对于已知像素，我们也应该强制它们遵循这个路径。
        # 下一步的时间是 next_t
        next_t = (s + 1) * dt
        
        # 计算已知像素在 next_t 时刻应有的理论值
        # theoretical_known = (1 - next_t) * initial_noise + next_t * sparse
        # 注意: sparse 在非 sensor 区域是 0，但在 mask 区域是 target 值
        
        theoretical_val = (1 - next_t) * initial_noise + next_t * sparse
        
        # 仅替换 Sensor 区域的值
        x = sensor_mask * theoretical_val + (1 - sensor_mask) * x
        
    return x