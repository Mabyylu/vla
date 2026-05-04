"""
Training script for PCAI model.

Demonstrates:
1. Training predictive coding hierarchy on reconstruction task
2. Learning active inference controller for curiosity-driven exploration
3. Monitoring free energy components during training
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.predictive_coding import HierarchicalPredictiveCoder
from src.active_inference import ActiveInferenceController, CuriosityDrivenExplorer


def generate_synthetic_data(
    n_samples: int = 10000,
    input_dim: int = 20,
    n_latent_factors: int = 5,
    noise_level: float = 0.1,
    device: str = 'cpu'
) -> torch.Tensor:
    """
    Generate synthetic data with known latent structure.
    
    Data is generated from a nonlinear mixture of latent factors,
    making it suitable for testing representation learning.
    """
    # Sample latent factors
    Z = torch.randn(n_samples, n_latent_factors, device=device)
    
    # Nonlinear mixing function
    W1 = torch.randn(n_latent_factors, input_dim // 2, device=device)
    W2 = torch.randn(input_dim // 2, input_dim, device=device)
    
    hidden = torch.relu(Z @ W1)
    X = torch.tanh(hidden @ W2)
    
    # Add noise
    X = X + torch.randn_like(X) * noise_level
    
    return X


def train_pc_model(
    model: HierarchicalPredictiveCoder,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    n_epochs: int,
    device: torch.device,
    log_interval: int = 10,
    save_dir: str = None
):
    """Train the predictive coding model."""
    
    history = {
        'total_fe': [],
        'reconstruction_loss': [],
        'layer_fes': []
    }
    
    model.train()
    
    for epoch in range(n_epochs):
        epoch_fe = 0.0
        epoch_recon = 0.0
        n_batches = 0
        
        for batch_idx, (x, ) in enumerate(dataloader):
            x = x.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass through PC hierarchy
            reconstruction, z, components = model(x)
            
            # Loss is total free energy
            loss = components['total_free_energy']
            
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_fe += components['total_free_energy'].item()
            epoch_recon += components['reconstruction'].item()
            n_batches += 1
            
            if batch_idx % log_interval == 0:
                print(f"Epoch {epoch} | Batch {batch_idx} | "
                      f"FE: {components['total_free_energy'].item():.4f} | "
                      f"Recon: {components['reconstruction'].item():.4f}")
        
        # Epoch summary
        avg_fe = epoch_fe / n_batches
        avg_recon = epoch_recon / n_batches
        
        history['total_fe'].append(avg_fe)
        history['reconstruction_loss'].append(avg_recon)
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Average Free Energy: {avg_fe:.4f}")
        print(f"  Average Reconstruction: {avg_recon:.4f}")
        
        # Save checkpoint
        if save_dir and (epoch + 1) % 50 == 0:
            checkpoint_path = Path(save_dir) / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history
            }, checkpoint_path)
            print(f"  Saved checkpoint to {checkpoint_path}")
    
    return history


def train_active_inference(
    pc_model: HierarchicalPredictiveCoder,
    ai_controller: ActiveInferenceController,
    n_episodes: int,
    episode_length: int,
    optimizer: optim.Optimizer,
    device: torch.device,
    log_interval: int = 10
):
    """Train the active inference controller."""
    
    history = {
        'expected_free_energy': [],
        'curiosity_bonus': [],
        'state_entropy': []
    }
    
    pc_model.eval()  # Keep PC model fixed during AI training
    
    for episode in range(n_episodes):
        episode_efe = 0.0
        
        # Initialize state
        state = torch.randn(1, pc_model.input_dim, device=device)
        
        for step in range(episode_length):
            # Encode current state
            with torch.no_grad():
                belief, all_beliefs = pc_model.encode(state)
            
            # Select action via active inference
            action, metrics = ai_controller(belief, state)
            
            # Apply action (simulate environment response)
            # In real scenario, this would be actual environment dynamics
            with torch.no_grad():
                next_state = state + ai_controller.transition_net(
                    torch.cat([state, action], dim=-1)
                )
                next_state = next_state + torch.randn_like(next_state) * 0.01
            
            # Update controller based on observed outcome
            optimizer.zero_grad()
            
            # Re-compute EFE with actual outcome for learning
            with torch.no_grad():
                next_belief, _ = pc_model.encode(next_state)
            
            # Policy loss: maximize likelihood of selected action under low-EFE distribution
            policy_params = ai_controller.policy_net(
                torch.cat([belief, action], dim=-1)
            )
            action_mean = policy_params[:, :ai_controller.action_dim]
            action_logvar = policy_params[:, ai_controller.action_dim:]
            
            # Negative log probability of taken action
            diff = action - action_mean
            log_prob = -0.5 * (diff.pow(2) / torch.exp(action_logvar)).sum(dim=-1, keepdim=True)
            log_prob = log_prob - 0.5 * action_logvar.sum(dim=-1, keepdim=True) - 0.5 * ai_controller.action_dim * np.log(2 * np.pi)
            
            # Weight by negative EFE (prefer actions that led to low EFE)
            efe_weight = -metrics['expected_free_energy']
            loss = -(log_prob * efe_weight).mean()
            
            loss.backward()
            optimizer.step()
            
            episode_efe += metrics['expected_free_energy']
            
            state = next_state
        
        avg_efe = episode_efe / episode_length
        history['expected_free_energy'].append(avg_efe)
        
        if episode % log_interval == 0:
            print(f"Episode {episode} | Avg EFE: {avg_efe:.4f}")
    
    return history


def main(config_path: str = "configs/config.yaml"):
    """Main training entry point."""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    save_dir = Path(config['training']['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic data
    print("\nGenerating synthetic data...")
    X = generate_synthetic_data(
        n_samples=config['data']['n_samples'],
        input_dim=config['model']['input_dim'],
        n_latent_factors=config['data']['n_latent_factors'],
        noise_level=config['data']['noise_level'],
        device=device
    )
    
    # Create dataloader
    dataset = TensorDataset(X)
    dataloader = DataLoader(
        dataset, 
        batch_size=config['training']['batch_size'],
        shuffle=True
    )
    
    # Initialize PC model
    print("\nInitializing Predictive Coding model...")
    pc_model = HierarchicalPredictiveCoder(
        input_dim=config['model']['input_dim'],
        layer_dims=config['model']['layer_dims'],
        noise_scale=config['model']['noise_scale'],
        inference_lr=config['model']['inference_lr'],
        n_inference_steps=config['model']['n_inference_steps'],
        n_hierarchy_iterations=config['model']['n_hierarchy_iterations']
    ).to(device)
    
    # Count parameters
    n_params = sum(p.numel() for p in pc_model.parameters() if p.requires_grad)
    print(f"PC Model parameters: {n_params:,}")
    
    # Initialize optimizer
    optimizer = optim.Adam(
        pc_model.parameters(),
        lr=config['training']['learning_rate']
    )
    
    # Train PC model
    print("\n=== Training Predictive Coding Model ===\n")
    pc_history = train_pc_model(
        pc_model,
        dataloader,
        optimizer,
        n_epochs=config['training']['n_epochs'],
        device=device,
        log_interval=config['training']['log_interval'],
        save_dir=str(save_dir)
    )
    
    # Save final model
    final_path = save_dir / "pc_model_final.pt"
    torch.save({
        'model_state_dict': pc_model.state_dict(),
        'config': config,
        'history': pc_history
    }, final_path)
    print(f"\nSaved final model to {final_path}")
    
    # Optionally train active inference controller
    if config.get('active_inference', {}).get('train', False):
        print("\n=== Training Active Inference Controller ===\n")
        
        ai_config = config['active_inference']
        ai_controller = ActiveInferenceController(
            pc_model=pc_model,
            action_dim=ai_config['action_dim'],
            state_dim=ai_config['state_dim'],
            hidden_dim=ai_config['hidden_dim'],
            planning_horizon=ai_config['planning_horizon'],
            n_samples=ai_config['n_samples'],
            temperature=ai_config['temperature']
        ).to(device)
        
        ai_optimizer = optim.Adam(
            ai_controller.parameters(),
            lr=ai_config['learning_rate']
        )
        
        ai_history = train_active_inference(
            pc_model,
            ai_controller,
            n_episodes=ai_config['n_episodes'],
            episode_length=ai_config['episode_length'],
            optimizer=ai_optimizer,
            device=device,
            log_interval=ai_config['log_interval']
        )
        
        # Save AI controller
        ai_path = save_dir / "ai_controller_final.pt"
        torch.save({
            'controller_state_dict': ai_controller.state_dict(),
            'history': ai_history
        }, ai_path)
        print(f"\nSaved AI controller to {ai_path}")
    
    print("\n=== Training Complete ===")
    print(f"Results saved to: {save_dir}")
    
    return pc_model, pc_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PCAI model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    args = parser.parse_args()
    
    main(args.config)
