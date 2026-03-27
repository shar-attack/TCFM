"""Test script to verify dual encoder (spatial + topology) integration"""
import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kyl.tcfm.models.unet import UNetVelocityMin

def test_without_topology():
    """Test original single encoder (spatial only)"""
    print("=" * 60)
    print("Testing UNet WITHOUT topology guidance (original mode)")
    print("=" * 60)
    
    net = UNetVelocityMin(
        in_channels=1, 
        out_channels=1,
        base_channels=32, 
        channel_mults=[1, 2, 4],
        time_emb_dim=128, 
        use_control_injection=True,
        use_topology_guidance=False  # Original mode
    )
    
    # Mock input
    B, H, W = 4, 64, 64
    x_t = torch.randn(B, 1, H, W)
    t = torch.rand(B)
    spatial_cond = torch.randn(B, 2, H, W)  # (sparse, sensor_mask)
    
    # Forward pass
    output = net(x_t, t, spatial_cond)
    
    print(f"✓ Input x_t: {x_t.shape}")
    print(f"✓ Spatial condition: {spatial_cond.shape}")
    print(f"✓ Output: {output.shape}")
    print(f"✓ Output range: [{output.min():.3f}, {output.max():.3f}]")
    print("✓ Single encoder test PASSED\n")
    return True

def test_with_topology():
    """Test dual encoder (spatial + topology)"""
    print("=" * 60)
    print("Testing UNet WITH topology guidance (dual encoder)")
    print("=" * 60)
    
    # Check if road_count.npy exists
    road_mask_path = "kyl/tcfm/outputs/road_union_thresh1e-3/road_count.npy"
    if not os.path.exists(road_mask_path):
        print(f"✗ Road mask not found: {road_mask_path}")
        print("  Please run aggregate_road_mask.py first")
        return False
    
    try:
        net = UNetVelocityMin(
            in_channels=1, 
            out_channels=1,
            base_channels=32, 
            channel_mults=[1, 2, 4],
            time_emb_dim=128, 
            use_control_injection=True,
            use_topology_guidance=True,  # Dual encoder mode
            road_mask_path=road_mask_path
        )
        
        print(f"✓ Graph structure built successfully")
        print(f"  - Number of road nodes: {len(net.road_pixel_coords)}")
        print(f"  - Number of edges: {net.edge_index.shape[1]}")
        print(f"  - Node coords range: [{net.node_coords_template.min():.2f}, {net.node_coords_template.max():.2f}]")
        
        # Mock input
        B, H, W = 4, 64, 64
        x_t = torch.randn(B, 1, H, W)
        t = torch.rand(B)
        spatial_cond = torch.randn(B, 2, H, W)  # (sparse, sensor_mask)
        
        # Forward pass
        output = net(x_t, t, spatial_cond)
        
        print(f"✓ Input x_t: {x_t.shape}")
        print(f"✓ Spatial condition: {spatial_cond.shape}")
        print(f"✓ Output: {output.shape}")
        print(f"✓ Output range: [{output.min():.3f}, {output.max():.3f}]")
        print("✓ Dual encoder test PASSED\n")
        return True
        
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("  Install torch_geometric to use topology guidance:")
        print("  conda install pytorch-geometric -c pyg -c conda-forge")
        return False
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_fusion_mechanism():
    """Test that fusion layer combines both encoders properly"""
    print("=" * 60)
    print("Testing encoder fusion mechanism")
    print("=" * 60)
    
    road_mask_path = "kyl/tcfm/outputs/road_union_thresh1e-3/road_count.npy"
    if not os.path.exists(road_mask_path):
        print(f"✗ Skipping fusion test: road mask not found")
        return False
    
    try:
        net = UNetVelocityMin(
            in_channels=1, 
            out_channels=1,
            base_channels=32, 
            channel_mults=[1, 2],  # Smaller for testing
            time_emb_dim=64, 
            use_control_injection=True,
            use_topology_guidance=True,
            road_mask_path=road_mask_path
        )
        
        # Check fusion layer exists
        assert hasattr(net, 'ctrl_fusion'), "Fusion layer not found"
        assert net.ctrl_fusion.in_channels == 64, "Fusion input channels mismatch (should be base_channels*2)"
        assert net.ctrl_fusion.out_channels == 32, "Fusion output channels mismatch (should be base_channels)"
        
        print(f"✓ Fusion layer: Conv2d(64 → 32)")
        print(f"✓ Combines spatial encoder ({32} ch) + topology encoder ({32} ch)")
        print("✓ Fusion mechanism PASSED\n")
        return True
        
    except Exception as e:
        print(f"✗ Fusion test failed: {e}")
        return False

if __name__ == "__main__":
    results = []
    
    # Test 1: Original mode (single encoder)
    results.append(("Single Encoder", test_without_topology()))
    
    # Test 2: Dual encoder mode
    results.append(("Dual Encoder", test_with_topology()))
    
    # Test 3: Fusion mechanism
    results.append(("Fusion Mechanism", test_fusion_mechanism()))
    
    # Summary
    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    if all_passed:
        print("\n🎉 All tests PASSED! Dual encoder integration successful.")
    else:
        print("\n⚠️  Some tests failed. Check dependencies and file paths.")
    
    sys.exit(0 if all_passed else 1)
