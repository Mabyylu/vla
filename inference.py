"""
Inference and demonstration script for PCAI model.

Shows:
1. Loading trained models
2. Encoding/decoding examples
3. Active inference in action
4. Visualization of free energy components
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictive_coding import HierarchicalPredictiveCoder
from src.active_inference import ActiveInferenceController, CuriosityDrivenExplorer


def load_model(checkpoint_path: str, config: dict = None) -> HierarchicalPredictiveCoder:
    """Load a trained PC model from checkpoint."""
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if config is None:
        config = checkpoint.get('config', None)
        if config is None:
            raise ValueError("Config must be provided or stored in checkpoint")
    
    model = HierarchicalPredictiveCoder(
        input_dim=config['model']['input_dim'],
        layer_dims=config['model']['layer_dims'],
        noise_scale=config['model']['noise_scale'],
        inference_lr=config['model']['inference_lr'],
        n_inference_steps=config['model']['n_inference_steps'],
        n_hierarchy_iterations=config['model']['n_hierarchy_iterations']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def load_controller(checkpoint_path: str, pc_model: HierarchicalPredictiveCoder, config: dict) -> ActiveInferenceController:
    """Load a trained AI controller from checkpoint."""
    
    ai_config = config.get('active_inference', {})
    
    controller = ActiveInferenceController(
        pc_model=pc_model,
        action_dim=ai_config['action_dim'],
        state_dim=ai_config['state_dim'],
        hidden_dim=ai_config['hidden_dim'],
        planning_horizon=ai_config['planning_horizon'],
        n_samples=ai_config['n_samples'],
        temperature=ai_config['temperature']
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    controller.load_state_dict(checkpoint['controller_state_dict'])
    return controller


def demonstrate_encoding(model: HierarchicalPredictiveCoder, x: torch.Tensor):
    """Demonstrate the encoding process with iterative refinement."""
    
    print("\n=== Encoding Demonstration ===\n")
    
    model.eval()
    
    with torch.no_grad():
        # Show belief refinement over iterations
        batch_size = x.shape[0]
        device = x.device
        
        # Initial bottom-up pass
        current_input = x
        initial_beliefs = []
        
        for layer in model.layers:
            belief = torch.relu(layer.recognition_weight(current_input))
            initial_beliefs.append(belief)
            current_input = belief
        
        print("Initial beliefs (bottom-up only):")
        for i, belief in enumerate(initial_beliefs):
            print(f"  Layer {i}: mean={belief.mean().item():.4f}, std={belief.std().item():.4f}")
        
        # Iterative refinement
        beliefs = initial_beliefs
        
        for iteration in range(model.n_hierarchy_iterations):
            new_beliefs = []
            top_down_error = None
            
            for i in reversed(range(len(model.layers))):
                layer = model.layers[i]
                
                if i == 0:
                    input_activation = x
                else:
                    input_activation = beliefs[i-1]
                
                belief, _, _ = layer.infer_belief(
                    input_activation,
                    top_down_error,
                    initial_belief=beliefs[i]
                )
                
                new_beliefs.insert(0, belief)
                
                with torch.no_grad():
                    prediction = layer.generative_weight(belief)
                    top_down_error = input_activation - prediction
            
            beliefs = new_beliefs
            
            print(f"\nAfter iteration {iteration + 1}:")
            for i, belief in enumerate(beliefs):
                print(f"  Layer {i}: mean={belief.mean().item():.4f}, std={belief.std().item():.4f}")
        
        # Final reconstruction
        z = beliefs[-1]
        reconstruction = model.decode(z, beliefs)
        
        recon_error = (x - reconstruction).pow(2).mean().item()
        print(f"\nFinal reconstruction MSE: {recon_error:.6f}")
        
        return beliefs, reconstruction


def demonstrate_active_inference(
    pc_model: HierarchicalPredictiveCoder,
    ai_controller: ActiveInferenceController,
    n_steps: int = 10
):
    """Demonstrate active inference controlling behavior."""
    
    print("\n=== Active Inference Demonstration ===\n")
    
    pc_model.eval()
    ai_controller.eval()
    
    device = next(pc_model.parameters()).device
    
    # Initialize at random state
    state = torch.randn(1, pc_model.input_dim, device=device)
    
    trajectory = [state.clone()]
    efe_history = []
    
    print(f"Starting state: mean={state.mean().item():.4f}, std={state.std().item():.4f}")
    print(f"Preferred state: mean={ai_controller.preferred_states.mean().item():.4f}\n")
    
    for step in range(n_steps):
        # Encode current state
        with torch.no_grad():
            belief, all_beliefs = pc_model.encode(state)
        
        # Select action via active inference
        with torch.no_grad():
            action, metrics = ai_controller(belief, state)
        
        # Apply action
        with torch.no_grad():
            next_state = state + ai_controller.transition_net(
                torch.cat([state, action], dim=-1)
            )
        
        trajectory.append(next_state.clone())
        efe_history.append(metrics['expected_free_energy'])
        
        print(f"Step {step + 1}:")
        print(f"  Action norm: {action.norm().item():.4f}")
        print(f"  Expected Free Energy: {metrics['expected_free_energy']:.4f}")
        print(f"  Next state distance from preference: "
              f"{(next_state - ai_controller.preferred_states).norm().item():.4f}")
        
        state = next_state
    
    # Summary
    print(f"\nTrajectory summary:")
    print(f"  Initial distance from preference: "
          f"{(trajectory[0] - ai_controller.preferred_states).norm().item():.4f}")
    print(f"  Final distance from preference: "
          f"{(trajectory[-1] - ai_controller.preferred_states).norm().item():.4f}")
    print(f"  Average EFE: {np.mean(efe_history):.4f}")
    
    return trajectory, efe_history


def analyze_free_energy_components(
    model: HierarchicalPredictiveCoder,
    x: torch.Tensor
):
    """Analyze the components of free energy."""
    
    print("\n=== Free Energy Component Analysis ===\n")
    
    model.eval()
    
    with torch.no_grad():
        reconstruction, z, components = model(x)
        
        print("Free Energy Components:")
        print(f"  Reconstruction error: {components['reconstruction'].item():.6f}")
        
        for key, value in components.items():
            if key.startswith('layer_') and key.endswith('_fe'):
                layer_num = key.replace('layer_', '').replace('_fe', '')
                print(f"  Layer {layer_num} free energy: {value.item():.6f}")
        
        print(f"  TOTAL FREE ENERGY: {components['total_free_energy'].item():.6f}")
        
        # Analyze precision parameters
        print("\nLearned Precision Parameters (inverse uncertainty):")
        for i, layer in enumerate(model.layers):
            precision = torch.nn.functional.softplus(layer.precision)
            print(f"  Layer {i}: mean={precision.mean().item():.4f}, "
                  f"min={precision.min().item():.4f}, max={precision.max().item():.4f}")
        
        return components


def run_demo(config_path: str = "configs/config.yaml", 
             checkpoint_path: str = None,
             n_samples: int = 5):
    """Run full demonstration."""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Generate test data
    from train import generate_synthetic_data
    
    X_test = generate_synthetic_data(
        n_samples=n_samples,
        input_dim=config['model']['input_dim'],
        n_latent_factors=config['data']['n_latent_factors'],
        noise_level=config['data']['noise_level'],
        device=device
    )
    
    # Load model if checkpoint provided, otherwise use random weights
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading model from {checkpoint_path}")
        model = load_model(checkpoint_path, config)
        model = model.to(device)
        model.eval()
    else:
        print("Using randomly initialized model")
        model = HierarchicalPredictiveCoder(
            input_dim=config['model']['input_dim'],
            layer_dims=config['model']['layer_dims'],
            noise_scale=config['model']['noise_scale'],
            inference_lr=config['model']['inference_lr'],
            n_inference_steps=config['model']['n_inference_steps'],
            n_hierarchy_iterations=config['model']['n_hierarchy_iterations']
        ).to(device)
    
    # Run demonstrations
    demonstrate_encoding(model, X_test)
    analyze_free_energy_components(model, X_test)
    
    # Active inference demo
    ai_config = config.get('active_inference', {})
    if ai_config.get('train', False):
        ai_controller = ActiveInferenceController(
            pc_model=model,
            action_dim=ai_config['action_dim'],
            state_dim=ai_config['state_dim'],
            hidden_dim=ai_config['hidden_dim'],
            planning_horizon=ai_config['planning_horizon'],
            n_samples=ai_config['n_samples'],
            temperature=ai_config['temperature']
        ).to(device)
        
        demonstrate_active_inference(model, ai_controller, n_steps=10)
    else:
        print("\n=== Skipping Active Inference Demo (not configured) ===")
    
    print("\n=== Demo Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCAI Inference Demo")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Number of samples for demo"
    )
    
    args = parser.parse_args()
    
    run_demo(args.config, args.checkpoint, args.n_samples)
