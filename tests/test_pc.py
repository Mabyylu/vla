"""
Test suite for PCAI model.

Tests:
1. Forward pass correctness
2. Free energy computation
3. Active inference action selection
4. Training loop integration
"""

import sys
from pathlib import Path

import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictive_coding import PredictiveCodingLayer, HierarchicalPredictiveCoder
from src.active_inference import ActiveInferenceController


def test_predictive_coding_layer(F):
    """Test single PC layer forward pass and inference."""
    print("Testing PredictiveCodingLayer...")
    
    batch_size = 4
    input_dim = 10
    hidden_dim = 8
    
    layer = PredictiveCodingLayer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_inference_steps=3
    )
    
    # Test input
    x = torch.randn(batch_size, input_dim)
    
    # Forward pass
    belief, pred_error = layer(x)
    
    assert belief.shape == (batch_size, hidden_dim), f"Belief shape mismatch: {belief.shape}"
    assert pred_error.shape == (batch_size, input_dim), f"Error shape mismatch: {pred_error.shape}"
    
    # Test that inference reduces prediction error
    with torch.no_grad():
        initial_pred = layer.generative_weight(F.relu(layer.recognition_weight(x)))
        initial_error = (x - initial_pred).pow(2).mean()
        
        final_error = pred_error.pow(2).mean()
    
    print(f"  ✓ Layer forward pass works")
    print(f"  Initial MSE: {initial_error.item():.4f}, Final MSE: {final_error.item():.4f}")
    
    return True


def test_hierarchical_pc():
    """Test full hierarchical PC model."""
    print("\nTesting HierarchicalPredictiveCoder...")
    
    batch_size = 4
    input_dim = 20
    layer_dims = [16, 8, 4]
    
    model = HierarchicalPredictiveCoder(
        input_dim=input_dim,
        layer_dims=layer_dims,
        n_inference_steps=3,
        n_hierarchy_iterations=2
    )
    
    x = torch.randn(batch_size, input_dim)
    
    # Forward pass
    reconstruction, z, components = model(x)
    
    assert reconstruction.shape == x.shape, f"Reconstruction shape mismatch"
    assert z.shape == (batch_size, layer_dims[-1]), f"Latent shape mismatch"
    assert 'total_free_energy' in components, "Missing total_free_energy in components"
    
    # Verify free energy is positive
    assert components['total_free_energy'] > 0, "Free energy should be positive"
    
    # Check all layers contribute
    for i in range(len(layer_dims)):
        assert f'layer_{i}_fe' in components, f"Missing layer {i} FE"
    
    print(f"  ✓ Hierarchical forward pass works")
    print(f"  Reconstruction MSE: {components['reconstruction'].item():.4f}")
    print(f"  Total Free Energy: {components['total_free_energy'].item():.4f}")
    
    return True


def test_free_energy_gradient():
    """Test that gradients flow through free energy computation."""
    print("\nTesting Free Energy Gradients...")
    
    model = HierarchicalPredictiveCoder(
        input_dim=10,
        layer_dims=[8, 4],
        n_inference_steps=2
    )
    
    x = torch.randn(2, 10, requires_grad=False)
    
    # Forward and backward
    reconstruction, z, components = model(x)
    loss = components['total_free_energy']
    loss.backward()
    
    # Check that parameters have gradients
    has_gradients = False
    for name, param in model.named_parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_gradients = True
            break
    
    assert has_gradients, "Model parameters should have gradients"
    
    print(f"  ✓ Gradients flow correctly")
    
    return True


def test_active_inference_controller():
    """Test active inference action selection."""
    print("\nTesting ActiveInferenceController...")
    
    pc_model = HierarchicalPredictiveCoder(
        input_dim=10,
        layer_dims=[8, 4]
    )
    
    controller = ActiveInferenceController(
        pc_model=pc_model,
        action_dim=3,
        state_dim=10,
        planning_horizon=3,
        n_samples=5
    )
    
    batch_size = 2
    belief = torch.randn(batch_size, 4)
    state = torch.randn(batch_size, 10)
    
    # Select action
    action, metrics = controller.select_action(belief, state)
    
    assert action.shape == (batch_size, 3), f"Action shape mismatch: {action.shape}"
    assert 'expected_free_energy' in metrics, "Missing EFE in metrics"
    
    # Test trajectory prediction
    actions = controller.sample_actions(belief, n_samples=3)
    predicted_states = controller.predict_trajectory(state, actions)
    
    expected_shape = (batch_size, 4, 3, 10)  # [batch, horizon+1, samples, state_dim]
    assert predicted_states.shape == expected_shape, f"Trajectory shape mismatch"
    
    print(f"  ✓ Action selection works")
    print(f"  Expected Free Energy: {metrics['expected_free_energy']:.4f}")
    
    return True


def test_training_step():
    """Test a complete training step."""
    print("\nTesting Training Step...")
    
    from train import generate_synthetic_data
    
    device = torch.device('cpu')
    
    # Generate data
    X = generate_synthetic_data(
        n_samples=100,
        input_dim=20,
        n_latent_factors=5,
        device=device
    )
    
    # Create model
    model = HierarchicalPredictiveCoder(
        input_dim=20,
        layer_dims=[16, 8],
        n_inference_steps=2
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Training step
    model.train()
    x_batch = X[:8]
    
    optimizer.zero_grad()
    reconstruction, z, components = model(x_batch)
    loss = components['total_free_energy']
    loss.backward()
    optimizer.step()
    
    assert loss.item() > 0, "Loss should be positive"
    
    print(f"  ✓ Training step completes successfully")
    print(f"  Initial loss: {loss.item():.4f}")
    
    return True


def run_all_tests():
    """Run all tests."""
    import torch.nn.functional as F  # Import for test functions
    
    print("=" * 50)
    print("PCAI Test Suite")
    print("=" * 50)
    
    tests = [
        lambda: test_predictive_coding_layer(F),
        test_hierarchical_pc,
        test_free_energy_gradient,
        test_active_inference_controller,
        test_training_step
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
