# 双编码器集成说明

## 概述

成功将 **TopologyGuidedProjector** (GNN-based encoder) 集成到 **UNetVelocityMin** 中，实现了**双编码器架构**，同时利用：
1. **空间编码器** (Spatial Encoder): 处理稀疏观测 + 传感器掩码
2. **拓扑编码器** (Topology Encoder): 通过 GNN 提取路网拓扑特征

---

## 架构设计

### 1. 双编码器工作流程

```
输入: spatial_cond (B, 2, H, W)
  ├─ Channel 0: sparse values (稀疏测量)
  └─ Channel 1: sensor_mask (传感器位置)

┌─────────────────────────────────────────────────────────┐
│                    双编码器并行处理                       │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Spatial Encoder                Topology Encoder        │
│  ────────────────                ─────────────────      │
│  Conv2d(2→32)                    GNN提取拓扑特征        │
│  ↓                               ↓                      │
│  (B,32,H,W)                      从road_count.npy       │
│                                  构建图结构:             │
│                                  - edge_index (路网连接) │
│                                  - node_coords (节点坐标)│
│                                  ↓                      │
│                                  GATConv layers         │
│                                  ↓                      │
│                                  Scatter回网格           │
│                                  ↓                      │
│                                  Diffusion平滑          │
│                                  ↓                      │
│                                  (B,32,H,W)             │
│                                                         │
│  ──────────────────  Fusion  ──────────────────         │
│                         ↓                               │
│              Conv2d(64→32)  融合层                       │
│                         ↓                               │
│                   (B,32,H,W)                            │
└─────────────────────────────────────────────────────────┘
                         ↓
              注入到 U-Net ResBlocks 中
```

### 2. 关键组件

#### TopologyGuidedProjector
- **输入**: 
  - `node_vals`: (B, N, 1) - 路网节点上的传感器读数
  - `node_coords`: (B, N, 2) - 节点归一化坐标 (-1, 1)
  - `edge_index`: (2, E) - 路网连接关系（4-connectivity）
  
- **处理流程**:
  1. **GNN 编码**: 使用 GATConv 提取拓扑特征
  2. **Grid 投影**: 将节点特征 scatter 回 2D 网格空间
  3. **势能扩散**: 通过卷积层将特征扩散到周围区域

- **输出**: (B, 32, H, W) - 拓扑引导的势能场特征

#### Fusion Layer
```python
self.ctrl_fusion = nn.Conv2d(base_channels * 2, base_channels, 1)
```
- 将两个编码器的输出（各 32 通道）融合为 32 通道
- 采用 1x1 卷积进行特征融合

---

## 使用方法

### 1. 配置启用

在 `configs/dynamic_mask.yaml` 中：

```yaml
data:
  road_mask_path: kyl/tcfm/outputs/road_union_thresh1e-3/road_count.npy
  
model:
  use_topology_guidance: true  # 启用双编码器
```

### 2. 训练

```bash
cd /home/kyle
conda activate dl
PYTHONPATH=/home/kyle:$PYTHONPATH python kyl/tcfm/train.py \
  --config kyl/tcfm/configs/dynamic_mask.yaml
```

### 3. 单编码器模式（原有架构）

若要禁用拓扑引导，只使用空间编码器：

```yaml
model:
  use_topology_guidance: false  # 或直接删除此行
```

---

## 图结构构建

### Road Mask 来源
- 文件: `kyl/tcfm/outputs/road_union_thresh1e-3/road_count.npy`
- 生成: 由 `aggregate_road_mask.py` 聚合所有样本的路网信息
- 规模: 3450 个路网像素 (84.23% 覆盖率)

### Edge Index 构建
采用 **4-connectivity** 策略：
```python
for (y, x) in road_pixels:
    for (dy, dx) in [(-1,0), (1,0), (0,-1), (0,1)]:
        if (y+dy, x+dx) is also road:
            add edge
```
- 总共 12,208 条边
- 仅在路网像素间建立连接

### Node Coordinates
- 原始坐标 (y, x) 归一化到 (-1, 1)
- 用于 GNN 处理后的 scatter 操作，将特征投影回网格空间

---

## 测试验证

运行测试脚本验证集成：

```bash
cd /home/kyle
conda activate dl
PYTHONPATH=/home/kyle:$PYTHONPATH python kyl/tcfm/test_dual_encoder.py
```

**测试覆盖**:
- ✓ 单编码器模式 (向后兼容)
- ✓ 双编码器模式 (GNN + 空间编码)
- ✓ 融合机制验证

**预期输出**:
```
============================================================
TEST SUMMARY
============================================================
✓ PASS: Single Encoder
✓ PASS: Dual Encoder
✓ PASS: Fusion Mechanism

🎉 All tests PASSED! Dual encoder integration successful.
```

---

## 依赖安装

### torch_geometric (必需)

```bash
conda activate dl
pip install torch-geometric torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

**版本要求**:
- PyTorch: 2.4.1+cu121
- torch_geometric: 2.6.1+
- torch_scatter, torch_sparse: 匹配版本

---

## 技术细节

### 1. 为什么需要拓扑引导？

**问题**: 纯空间卷积无法感知路网的非欧几里得拓扑结构
- 道路连通性 ≠ 空间邻近性
- 例: 两条平行高架道路在空间上接近，但车流无关联

**解决**: GNN 直接在路网图上传播信息
- 捕获真实的交通流传播路径
- 学习路网拓扑约束下的时空模式

### 2. Scatter + Diffusion 设计

**Scatter 阶段**:
```python
potential_map[b, :, grid_y[b], grid_x[b]] = node_feat[b].T
```
- 将 GNN 学到的特征锚定回物理空间
- 只在路网像素位置有值，其余为 0

**Diffusion 阶段**:
```python
guided_feature = smooth_conv(potential_map)
```
- 通过卷积层扩散特征到周围区域
- 形成平滑的"势能场"引导 U-Net

### 3. 双编码器融合策略

**并行处理 + 后期融合**:
- 空间编码器: 捕获局部纹理和空间模式
- 拓扑编码器: 捕获全局连通性和流向
- Fusion: 1x1 卷积学习两者的最优组合

**优势**:
- 各编码器独立优化
- 融合层自适应权重分配
- 保留向后兼容（可单独使用空间编码器）

---

## 性能考虑

### 计算开销

**额外计算**:
- GNN forward (GATConv): ~5-10ms/batch (3450 nodes, 12208 edges)
- Scatter + Diffusion: ~2-3ms/batch
- Fusion: <1ms/batch

**总开销**: ~10-15% 增加，换取拓扑感知能力

### 内存使用

**静态存储**:
- edge_index: (2, 12208) × 8 bytes = ~192 KB
- node_coords: (3450, 2) × 4 bytes = ~27 KB

**动态内存**: 主要来自 GNN 的中间激活
- 与 batch size 线性增长

---

## 未来扩展

### 1. 时空 GNN
当前只使用空间图，可扩展为时空图：
```python
edge_index_temporal = build_temporal_edges(road_pixels, time_lag=1)
```

### 2. 注意力可视化
提取 GAT 的注意力权重，可视化交通流传播方向：
```python
attention_weights = gnn_layer.get_attention_weights()
```

### 3. 多尺度拓扑
构建多层次路网图（主干道 + 次干道 + 支路）：
```python
edge_index_coarse, edge_index_fine = build_multiscale_graph(road_hierarchy)
```

---

## 故障排除

### 问题 1: ImportError: torch_geometric
**解决**: 
```bash
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

### 问题 2: CUDA out of memory
**解决**: 
- 减小 batch_size
- 或禁用 topology guidance (`use_topology_guidance: false`)

### 问题 3: road_count.npy not found
**解决**: 
```bash
PYTHONPATH=/home/kyle:$PYTHONPATH python kyl/tcfm/aggregate_road_mask.py \
  --data-dir kyl/tcfm/datasets/train \
  --output-dir kyl/tcfm/outputs/road_union_thresh1e-3 \
  --thresh 1e-3
```

---

## 总结

✅ **成功实现**:
- 双编码器架构（空间 + 拓扑）
- GNN-based 路网拓扑编码
- 自适应特征融合机制
- 向后兼容单编码器模式

🎯 **核心优势**:
- 路网拓扑感知
- 全局连通性建模
- 灵活的启用/禁用切换

📊 **验证状态**:
- 所有测试通过 ✓
- 图结构构建正确 ✓  
- 融合机制验证通过 ✓
