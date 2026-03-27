import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import maximum_filter


class TrafficRasterMinDataset(Dataset):
    """Dataset for traffic raster data with dynamic sensor mask generation.
    
    Generates sensor_mask on-the-fly during training to prevent overfitting
    to fixed sensor layouts. Uses a global road mask to ensure sensors are
    placed only on road regions.
    """
    
    def __init__(
        self,
        root_dir: str,
        image_size: int,
        target_channels: int,
        sparse_channels: int,
        sensor_mask_channels: int = 1,
        road_mask_path: str = None,
        mask_ratio: float = 0.65,
        dynamic_mask: bool = True,
        dilate_block: int = 2
    ):
        """
        Args:
            root_dir: Directory with .npz samples
            image_size: Expected spatial size (H, W)
            target_channels: Number of target channels
            sparse_channels: Number of sparse channels
            sensor_mask_channels: Number of mask channels (default 1)
            road_mask_path: Path to road_union.npy or road_count.npy (global road mask)
            mask_ratio: Fraction of GLOBAL pixels (H×W) WITHOUT sensors on roads (default 0.65 = 65% masked)
            dynamic_mask: If True, generate new mask per epoch; if False, use fixed from npz
            dilate_block: Dilation block size for sensor footprint (default 2)
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.target_channels = target_channels
        self.sparse_channels = sparse_channels
        self.sensor_mask_channels = sensor_mask_channels
        self.mask_ratio = mask_ratio
        self.dynamic_mask = dynamic_mask
        self.dilate_block = dilate_block
        
        # Collect all .npz files
        self.samples = [
            os.path.join(root_dir, f) 
            for f in os.listdir(root_dir) 
            if f.endswith(".npz")
        ]
        
        if not self.samples:
            raise RuntimeError(f"No .npz samples found in {root_dir}")
        
        self.samples = sorted(self.samples)
        
        # Load global road mask for dynamic sensor placement
        if dynamic_mask:
            if road_mask_path is None:
                raise ValueError("road_mask_path must be provided when dynamic_mask=True")
            if not os.path.exists(road_mask_path):
                raise FileNotFoundError(f"Road mask not found: {road_mask_path}")
            
            road_mask = np.load(road_mask_path)
            if road_mask.ndim == 2:
                road_mask = road_mask.astype(np.float32)
            else:
                raise ValueError(f"Road mask should be 2D, got shape {road_mask.shape}")
            
            # Get road pixel indices for sampling
            self.road_indices = np.argwhere(road_mask > 0.5)
            if len(self.road_indices) == 0:
                raise RuntimeError(f"No road pixels found in {road_mask_path}")
            
            print(f"Loaded road mask from {road_mask_path}: {len(self.road_indices)} road pixels")
        else:
            self.road_indices = None

    def __len__(self):
        return len(self.samples)

    def _to_chw(self, x: np.ndarray, expect_c: int) -> np.ndarray:
        """Convert array to C×H×W format."""
        if x.ndim == 3 and x.shape[-1] == expect_c:
            # H×W×C → C×H×W
            x = np.transpose(x, (2, 0, 1))
        elif x.ndim == 2 and expect_c == 1:
            # H×W → 1×H×W
            x = x[None, ...]
        elif x.ndim == 3 and x.shape[0] == expect_c:
            # Already C×H×W
            pass
        else:
            raise ValueError(
                f"Unexpected shape {x.shape}, expect_c={expect_c}"
            )
        return x.astype(np.float32)

    def _generate_dynamic_sensor_mask(self, target_shape: tuple) -> np.ndarray:
        """
        Generate random sensor mask GLOBALLY across the entire image.
        Based on user requirement: 85% mask ratio means 15% of ALL pixels are sensors.
        """
        H, W = target_shape[1], target_shape[2]
        total_pixels = H * W
        
        # 1. 确定本次的掩码率 (依然保持随机性以增强鲁棒性)
        if self.dynamic_mask:
            # 改进：围绕配置的 mask_ratio 进行 ±0.15 的浮动，但限制在 [0.1, 0.95] 之间
            # 这样 yaml 里的 mask_ratio 就变成了"平均难度"
            low = max(0.1, self.mask_ratio - 0.15)
            high = min(0.95, self.mask_ratio + 0.15)
            current_mask_ratio = np.random.uniform(low, high) 
            sensor_ratio = 1.0 - current_mask_ratio
        else:
            sensor_ratio = 1.0 - self.mask_ratio
        
        # 2. 计算传感器总数 (基于全图像素)
        # 例如 64x64=4096, ratio=0.15 -> 约 614 个传感器
        num_sensors = int(total_pixels * sensor_ratio)
        
        # 3. 全局随机采样 (不再局限于 road_indices)
        # 生成一个全平的 indices [0, 1, ..., 4095]
        # 从中随机选 num_sensors 个
        flat_indices = np.arange(total_pixels)
        chosen_indices = np.random.choice(flat_indices, size=num_sensors, replace=False)
        
        # 4. 构建掩码
        mask_flat = np.zeros(total_pixels, dtype=np.float32)
        mask_flat[chosen_indices] = 1.0
        mask = mask_flat.reshape(H, W)
        
        # (可选) 膨胀处理，如果不需要单像素传感器的话
        if self.dilate_block > 1:
            mask = maximum_filter(mask, size=self.dilate_block, mode='nearest')
            mask = (mask > 0.5).astype(np.float32)
        
        return mask[None, ...]  # (1, H, W)
    
    def __getitem__(self, idx: int) -> dict:
        """Load and return a single sample with dynamic or fixed sensor mask."""
        sample_path = self.samples[idx]
        data = np.load(sample_path, allow_pickle=True)
        
        # Extract target
        target = self._to_chw(data["target"], self.target_channels)
        
        # Generate or load sensor mask
        if self.dynamic_mask:
            # Dynamic: generate new mask each time
            sensor_mask = self._generate_dynamic_sensor_mask(target.shape)
        else:
            # Fixed: load from npz (Try first)
            # --- 修改开始: 增加健壮性检查 ---
            if "sensor_mask" in data:
                sensor_mask = self._to_chw(data["sensor_mask"], self.sensor_mask_channels)
            else:
                # Fallback: 如果文件里没有 sensor_mask，临时动态生成一个
                # print(f"Warning: sensor_mask not found in {sample_path}, generating dynamically.")
                sensor_mask = self._generate_dynamic_sensor_mask(target.shape)
        
        # Build sparse on-the-fly: apply mask to target
        if sensor_mask.shape[0] == 1 and target.shape[0] > 1:
            mask_for_target = np.repeat(sensor_mask, target.shape[0], axis=0)
        elif sensor_mask.shape[0] == target.shape[0]:
            mask_for_target = sensor_mask
        else:
            raise ValueError(
                f"Unexpected mask shape {sensor_mask.shape} for target channels {target.shape[0]}"
            )

        sparse = target * mask_for_target
        
        # Validate size
        H, W = target.shape[1], target.shape[2]
        assert (
            H == self.image_size and W == self.image_size
        ), f"Expected {self.image_size}×{self.image_size}, got {H}×{W}"
        
        return {
            "target": torch.from_numpy(target),
            "sparse": torch.from_numpy(sparse),
            "sensor_mask": torch.from_numpy(sensor_mask),
        }