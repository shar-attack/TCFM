import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    print("Warning: torch_geometric not installed. TopologyGuidedProjector will not be available.")


def get_num_groups(num_channels):
    """Get appropriate number of groups for GroupNorm."""
    for num_groups in [32, 16, 8, 4, 2, 1]:
        if num_channels % num_groups == 0:
            return num_groups
    return 1


class TopologyGuidedProjector(nn.Module):
    """
    GNN-based encoder that extracts topological features from road network
    and projects them back to grid space as a guiding potential field.
    
    This module:
    1. Uses Graph Attention Network (GAT) to capture road topology
    2. Scatters learned features back to spatial grid
    3. Applies diffusion via convolution to create smooth potential field
    """
    def __init__(self, node_in_dim, hidden_dim, grid_out_dim):
        super().__init__()
        if not HAS_TORCH_GEOMETRIC:
            raise ImportError("TopologyGuidedProjector requires torch_geometric. "
                            "Install it with: pip install torch_geometric")
        
        # 1. GNN Encoder: 提取拓扑特征
        # Graph 结构(edge_index)需要根据路网提前构建好
        self.gnn1 = GATConv(node_in_dim, hidden_dim, heads=4, concat=True)
        self.gnn2 = GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)
        
        # 2. 特征平滑层: 将散布后的稀疏点变成平滑的势能场
        self.smooth_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(get_num_groups(hidden_dim), hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, grid_out_dim, kernel_size=1)  # 映射回 UNet 的维度
        )

    def forward(self, sparse_values, node_coords, edge_index, grid_size):
        """
        Args:
            sparse_values: [B, N, 1] 传感器读数
            node_coords: [B, N, 2] 传感器在 Grid 上的 (y, x) 归一化坐标 (-1, 1)
            edge_index: [2, E] 路网连接关系
            grid_size: (H, W) 目标网格大小
        
        Returns:
            guided_feature: [B, grid_out_dim, H, W] 势能场引导特征
        """
        B, N, _ = sparse_values.shape
        H, W = grid_size
        
        # --- A. GNN 提取拓扑特征 ---
        # 假设 batch size > 1，这里需要处理 Batch Graph 的逻辑
        # 为简化演示假设 B=1 或使用 reshape
        # 实际使用建议用 pytorch_geometric 的 Batch 对象
        node_feat = self.gnn1(sparse_values.view(-1, 1), edge_index)
        node_feat = F.elu(node_feat)
        node_feat = self.gnn2(node_feat, edge_index)  # [Total_Nodes, hidden_dim]
        
        # Reshape 回 [B, N, D]
        node_feat = node_feat.view(B, N, -1)
        
        # --- B. 投影回 Grid 空间 (Scatter) ---
        # 初始化一个全 0 的势能图
        D = node_feat.shape[-1]
        potential_map = torch.zeros(B, D, H, W, device=sparse_values.device)
        
        # 将归一化坐标 (-1, 1) 转换为网格坐标 (0, H-1)
        # node_coords 假设是 (y, x) 格式
        grid_y = ((node_coords[..., 0] * 0.5 + 0.5) * (H - 1)).long().clamp(0, H-1)
        grid_x = ((node_coords[..., 1] * 0.5 + 0.5) * (W - 1)).long().clamp(0, W-1)
        
        # 将 GNN 特征填入对应的 (y, x)
        # 这一步极其关键：它把抽象的拓扑特征"锚定"回了物理空间
        for b in range(B):
            # 注意：如果有重叠点，可以考虑求平均或加权
            potential_map[b, :, grid_y[b], grid_x[b]] = node_feat[b].T
            
        # --- C. 势能扩散 (Diffusion) ---
        # 现在的 potential_map 只有传感器点有值，其他是 0
        # 用卷积层将其"晕染"开，形成一个局部区域的引导场
        guided_feature = self.smooth_conv(potential_map)
        
        return guided_feature


class ResBlock(nn.Module):  
    def __init__(self, in_ch, out_ch, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(get_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(get_num_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        # For training from scratch, initializing with 1.0 allows gradients to flow from condition immediately.
        # Zero init is typically used for fine-tuning pretrained models (ControlNet style).
        self.control_scale = nn.Parameter(torch.ones(1))

    def forward(self, x, t_emb, control_feat=None):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(t_emb)[:, :, None, None]

        if control_feat is not None:
            # Align spatial size
            if control_feat.shape[-2:] != h.shape[-2:]:
                control_feat = F.interpolate(control_feat, size=h.shape[-2:], mode="bilinear")
            # Expect channels already projected to match h
            control_feat = self.control_scale * control_feat
            h = h + control_feat

        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class UNetVelocityMin(nn.Module):
    """
    Minimal U-Net velocity field with spatial control injection.
    
    Inputs:
      - x_t: (B,C,H,W) - current state
      - t:   (B,) in [0,1] - timestep
      - spatial_cond: (B,2,H,W) - inpainting condition
        Channel 0: sparse measurements (known values at sensor locations)
        Channel 1: sensor mask (binary indicator of known/unknown regions)
    """
    def __init__(self, in_channels: int, out_channels: int, base_channels: int,
                 channel_mults, time_emb_dim: int, use_control_injection: bool=True,
                 use_topology_guidance: bool=False, road_mask_path: str=None):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Initialize topology guidance
        self.use_topology_guidance = use_topology_guidance
        if use_topology_guidance:
            if road_mask_path is None:
                raise ValueError("road_mask_path must be provided when use_topology_guidance=True")
            self.topology_projector = TopologyGuidedProjector(
                node_in_dim=1,  # Sparse sensor values (1 channel)
                hidden_dim=base_channels,
                grid_out_dim=base_channels
            )
            # Build graph structure from road mask
            self._build_graph_structure(road_mask_path)
        else:
            self.topology_projector = None
            self.edge_index = None
            self.node_coords = None
        chs = [base_channels * m for m in channel_mults]
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()

        prev_ch = in_channels
        for ch in chs:
            self.down.append(ResBlock(prev_ch, ch, time_emb_dim))
            prev_ch = ch

        self.mid = ResBlock(prev_ch, prev_ch, time_emb_dim)

        for ch in reversed(chs):
            self.up.append(ResBlock(prev_ch + ch, ch, time_emb_dim))
            prev_ch = ch

        self.out = nn.Sequential(
            nn.GroupNorm(get_num_groups(prev_ch), prev_ch),
            nn.SiLU(),
            nn.Conv2d(prev_ch, out_channels, 3, padding=1),
        )
        self.use_control_injection = use_control_injection
        if use_control_injection:
            # Control encoder: (sparse + sensor_mask) 2-channel input to base_channels
            # Channel 0: sparse observations, Channel 1: sensor mask (inpainting indicator)
            self.ctrl_encoder = nn.Conv2d(2, base_channels, 3, padding=1)
            # Project control features to each block's channel width
            self.ctrl_proj_down = nn.ModuleList([nn.Conv2d(base_channels, ch, 1) for ch in chs])
            self.ctrl_proj_up = nn.ModuleList([nn.Conv2d(base_channels, ch, 1) for ch in reversed(chs)])
            # If topology guidance is enabled, need to fuse both encoders
            if use_topology_guidance:
                # Fusion layer: combine ctrl_encoder and topology features
                self.ctrl_fusion = nn.Conv2d(base_channels * 2, base_channels, 1)

    def forward(self, x_t, t, spatial_cond):
        B, C, H, W = x_t.shape
        t_emb = self.time_mlp(t.view(B,1))
        
        # Prepare spatial condition for control injection
        if self.use_control_injection:
            cond_encoded = self.ctrl_encoder(spatial_cond)  # (B, 2, H, W) -> (B, base_channels, H, W)
            
            # If topology guidance is enabled, fuse with GNN features
            if self.use_topology_guidance:
                # Extract sparse values and coordinates from spatial_cond
                sparse_values = spatial_cond[:, 0:1, :, :]  # (B, 1, H, W)
                sensor_mask = spatial_cond[:, 1:2, :, :]    # (B, 1, H, W)
                
                # Get sensor locations (where mask == 1)
                node_vals, node_coords_batch = self._extract_node_features(sparse_values, sensor_mask)
                
                # Run topology projector
                topology_features = self.topology_projector(
                    node_vals, 
                    node_coords_batch, 
                    self.edge_index.to(x_t.device),
                    grid_size=(H, W)
                )  # (B, base_channels, H, W)
                
                # Fuse both encoders
                cond_encoded = self.ctrl_fusion(
                    torch.cat([cond_encoded, topology_features], dim=1)
                )  # (B, base_channels*2, H, W) -> (B, base_channels, H, W)
        else:
            cond_encoded = spatial_cond
        
        # Make pyramid from spatial_cond by simple downsampling
        cond_pyr = [F.interpolate(cond_encoded, size=(H,W), mode="bilinear")]
        for i in range(1, len(self.down)):
            s = 2**i
            cond_pyr.append(F.interpolate(cond_encoded, size=(H//s, W//s), mode="bilinear"))

        hs = []
        h = x_t
        for i, blk in enumerate(self.down):
            ctrl = self.ctrl_proj_down[i](cond_pyr[i]) if self.use_control_injection else None
            h = blk(h, t_emb, ctrl)
            hs.append(h)
            h = F.avg_pool2d(h, 2)

        h = self.mid(h, t_emb, None)

        for i, blk in enumerate(self.up):
            skip = hs[-(i+1)]
            # Upsample h to match skip dimensions
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            ctrl = self.ctrl_proj_up[i](cond_pyr[len(self.up)-1-i]) if self.use_control_injection else None
            h = blk(h, t_emb, ctrl)

        return self.out(h)
    
    def _build_graph_structure(self, road_mask_path: str):
        """Build edge_index and node_coords from road mask"""
        import numpy as np
        road_count = np.load(road_mask_path)  # (H, W)
        H, W = road_count.shape
        
        # Find road pixels (non-zero)
        road_pixels = np.argwhere(road_count > 0)  # (N, 2) in (y, x) format
        num_nodes = len(road_pixels)
        
        # Build edge_index: 4-connectivity on road network
        edges = []
        pixel_to_idx = {tuple(pix): i for i, pix in enumerate(road_pixels)}
        
        for i, (y, x) in enumerate(road_pixels):
            # Check 4 neighbors
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = y + dy, x + dx
                if (ny, nx) in pixel_to_idx:
                    j = pixel_to_idx[(ny, nx)]
                    edges.append([i, j])
        
        if len(edges) > 0:
            edge_index = torch.tensor(edges, dtype=torch.long).T  # (2, E)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Store static graph structure
        self.edge_index = edge_index
        # Convert pixel coords to normalized coords (-1, 1)
        node_coords_norm = torch.zeros((num_nodes, 2), dtype=torch.float32)
        node_coords_norm[:, 0] = torch.from_numpy((road_pixels[:, 0] / (H - 1)) * 2 - 1).float()  # y
        node_coords_norm[:, 1] = torch.from_numpy((road_pixels[:, 1] / (W - 1)) * 2 - 1).float()  # x
        self.road_pixel_coords = torch.tensor(road_pixels, dtype=torch.long)  # (N, 2) in (y, x)
        self.node_coords_template = node_coords_norm  # (N, 2) normalized coords
    
    def _extract_node_features(self, sparse_values, sensor_mask):
        """Extract node features from sparse observations based on sensor locations
        
        Args:
            sparse_values: (B, 1, H, W)
            sensor_mask: (B, 1, H, W)
        
        Returns:
            node_vals: (B, N, 1) - values at road pixels
            node_coords: (B, N, 2) - normalized coordinates
        """
        B, _, H, W = sparse_values.shape
        device = sparse_values.device
        
        # Extract values at road pixels
        y_coords = self.road_pixel_coords[:, 0]  # (N,)
        x_coords = self.road_pixel_coords[:, 1]  # (N,)
        
        # Gather values: (B, 1, H, W) -> (B, N, 1)
        node_vals = sparse_values[:, 0, y_coords, x_coords].unsqueeze(-1)  # (B, N, 1)
        
        # Repeat normalized coordinates for batch
        node_coords = self.node_coords_template.unsqueeze(0).repeat(B, 1, 1).to(device)  # (B, N, 2)
        
        return node_vals, node_coords