"""
Predictive Coding Autoencoder with Active Inference (PCAI)
==========================================================
Core module implementing hierarchical predictive coding layers.

Key Innovation: Bidirectional error propagation minimizing variational free energy
without explicit KL divergence terms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional


class PredictiveCodingLayer(nn.Module):
    """
    A single layer in the predictive coding hierarchy.
    
    Each layer:
    1. Receives top-down prediction from higher layer
    2. Computes prediction error (bottom-up signal)
    3. Updates belief state to minimize local free energy
    4. Sends prediction downward and error upward
    
    Mathematical formulation:
    ε_l = x_l - g(W_l · z_{l+1})  [prediction error]
    dz_l/dt = -∂F/∂z_l            [belief update]
    """
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int,
        noise_scale: float = 0.1,
        learning_rate: float = 0.01,
        n_inference_steps: int = 10
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.noise_scale = noise_scale
        self.learning_rate = learning_rate
        self.n_inference_steps = n_inference_steps
        
        # Top-down generative weights
        self.generative_weight = nn.Linear(hidden_dim, input_dim)
        
        # Bottom-up recognition weights (for initialization)
        self.recognition_weight = nn.Linear(input_dim, hidden_dim)
        
        # Precision parameters (inverse variance of prediction errors)
        # Learned per dimension for adaptive uncertainty
        self.precision = nn.Parameter(torch.ones(input_dim))
        
        # Prior mean and variance for this layer's latent
        self.prior_mean = nn.Parameter(torch.zeros(hidden_dim))
        self.prior_variance = nn.Parameter(torch.ones(hidden_dim))
        
    def initialize_belief(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize belief state from bottom-up pass with noise."""
        # This is a placeholder; actual initialization happens in inference
        return torch.randn(batch_size, self.hidden_dim, device=device) * 0.1
    
    def compute_prediction_error(
        self, 
        input_activation: torch.Tensor, 
        belief_state: torch.Tensor
    ) -> torch.Tensor:
        """Compute prediction error: ε = x - g(z)"""
        prediction = self.generative_weight(belief_state)
        error = input_activation - prediction
        return error, prediction
    
    def compute_free_energy_gradient(
        self,
        belief_state: torch.Tensor,
        prediction_error: torch.Tensor,
        top_down_error: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute gradient of free energy w.r.t. belief state.
        
        ∂F/∂z = -W^T · (precision ⊙ ε) + (z - μ_prior) / σ²_prior
        
        If top_down_error is provided, also include pressure from above.
        """
        # Bottom-up pressure from prediction error
        precision_weighted_error = prediction_error * F.softplus(self.precision)
        generative_grad = F.linear(
            precision_weighted_error, 
            self.generative_weight.weight.T  # Transpose: (input_dim, hidden_dim) -> (hidden_dim, input_dim)
        )
        
        # Top-down pressure from prior (or higher layer)
        prior_pressure = (belief_state - self.prior_mean) / F.softplus(self.prior_variance)
        
        # Combine pressures
        if top_down_error is not None:
            # Pressure from layer above trying to explain this layer's belief
            # top_down_error has shape [batch, input_dim], need to project to hidden_dim
            td_precision = F.softplus(torch.ones_like(belief_state))  # Use belief-space precision
            top_down_pressure = F.linear(
                top_down_error * F.softplus(self.precision),
                self.generative_weight.weight  # (input_dim, hidden_dim)
            )
            total_gradient = generative_grad + prior_pressure + top_down_pressure
        else:
            total_gradient = generative_grad + prior_pressure
            
        return -total_gradient  # Negative because we want to minimize F
    
    def infer_belief(
        self,
        input_activation: torch.Tensor,
        top_down_error: Optional[torch.Tensor] = None,
        initial_belief: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform iterative inference to find belief state minimizing free energy.
        
        Uses gradient descent on belief states (not weights).
        Returns final belief and associated prediction error.
        """
        batch_size = input_activation.shape[0]
        device = input_activation.device
        
        # Initialize belief
        if initial_belief is None:
            # Quick bottom-up initialization
            with torch.no_grad():
                initial_belief = F.relu(self.recognition_weight(input_activation))
                initial_belief = initial_belief + torch.randn_like(initial_belief) * self.noise_scale
        
        belief = initial_belief.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([belief], lr=self.learning_rate)
        
        prediction_error = None
        
        for step in range(self.n_inference_steps):
            optimizer.zero_grad()
            
            error, _ = self.compute_prediction_error(input_activation, belief)
            
            # Compute free energy gradient
            fe_grad = self.compute_free_energy_gradient(belief, error, top_down_error)
            
            # Manual gradient step (more control than autograd here)
            with torch.no_grad():
                belief = belief - self.learning_rate * fe_grad
                belief = belief.clamp(-10, 10)  # Prevent explosion
            
            belief = belief.requires_grad_(True)
            prediction_error = error.detach()
        
        return belief, prediction_error
    
    def forward(
        self,
        input_activation: torch.Tensor,
        top_down_error: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: infer belief and compute errors.
        
        Returns:
            belief_state: Refined latent representation
            prediction_error: Bottom-up error signal
        """
        belief, pred_error = self.infer_belief(input_activation, top_down_error)
        
        return belief, pred_error


class HierarchicalPredictiveCoder(nn.Module):
    """
    Multi-layer predictive coding hierarchy.
    
    Architecture:
    - Input layer receives data
    - Each hidden layer predicts activity of layer below
    - Top layer has prior distribution
    - Inference proceeds iteratively from bottom to top and back
    
    Key insight: Unlike feedforward networks, information flows bidirectionally
    during inference, allowing for recurrent refinement of beliefs.
    """
    
    def __init__(
        self,
        input_dim: int,
        layer_dims: List[int],
        noise_scale: float = 0.1,
        inference_lr: float = 0.01,
        n_inference_steps: int = 10,
        n_hierarchy_iterations: int = 3
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.layer_dims = layer_dims
        self.n_hierarchy_iterations = n_hierarchy_iterations
        
        # Build hierarchy
        self.layers = nn.ModuleList()
        
        # Input to first hidden
        self.layers.append(PredictiveCodingLayer(
            input_dim=input_dim,
            hidden_dim=layer_dims[0],
            noise_scale=noise_scale,
            learning_rate=inference_lr,
            n_inference_steps=n_inference_steps
        ))
        
        # Hidden to hidden
        for i in range(len(layer_dims) - 1):
            self.layers.append(PredictiveCodingLayer(
                input_dim=layer_dims[i],
                hidden_dim=layer_dims[i+1],
                noise_scale=noise_scale,
                learning_rate=inference_lr,
                n_inference_steps=n_inference_steps
            ))
        
        # Store intermediate states
        self.beliefs = []
        self.errors = []
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Encode input through predictive coding hierarchy.
        
        Unlike standard encoders, this performs iterative inference
        to find the most likely latent configuration given the input.
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Initialize all layers with quick bottom-up pass
        current_input = x
        initial_beliefs = []
        
        with torch.no_grad():
            for layer in self.layers:
                belief = F.relu(layer.recognition_weight(current_input))
                initial_beliefs.append(belief)
                current_input = belief
        
        # Iterative hierarchical inference
        beliefs = initial_beliefs
        
        for iteration in range(self.n_hierarchy_iterations):
            new_beliefs = []
            top_down_error = None
            
            # Process from top to bottom (refining with top-down predictions)
            for i in reversed(range(len(self.layers))):
                layer = self.layers[i]
                
                # Get input activation (from layer below or original input)
                if i == 0:
                    input_activation = x
                else:
                    input_activation = beliefs[i-1]
                
                # Infer belief with top-down context
                belief, _ = layer.infer_belief(
                    input_activation, 
                    top_down_error,
                    initial_belief=beliefs[i]
                )
                
                new_beliefs.insert(0, belief)
                
                # Compute top-down error for next (lower) layer
                with torch.no_grad():
                    prediction = layer.generative_weight(belief)
                    top_down_error = input_activation - prediction
            
            beliefs = new_beliefs
        
        self.beliefs = beliefs
        return beliefs[-1], beliefs  # Return top-level belief and all beliefs
    
    def decode(self, z: torch.Tensor, all_beliefs: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        Decode from latent space using generative pathway.
        
        If beliefs are provided, uses them for skip connections.
        """
        current = z
        
        # Generate from top to bottom
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            current = F.relu(layer.generative_weight(current))
        
        return current
    
    def compute_total_free_energy(
        self,
        x: torch.Tensor,
        beliefs: List[torch.Tensor],
        reconstruction: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute total variational free energy across hierarchy.
        
        F = Σ_l [½ ε_l^T · precision_l · ε_l + ½ KL(q(z_l) || p(z_l))]
        
        This replaces the VAE ELBO with explicit prediction error terms.
        """
        total_fe = 0.0
        components = {}
        
        # Reconstruction error (at input layer)
        recon_error = (x - reconstruction).pow(2).sum(dim=-1)
        components['reconstruction'] = recon_error.mean()
        total_fe = total_fe + recon_error.mean()
        
        # Layer-wise prediction errors
        current_input = x
        for i, layer in enumerate(self.layers):
            belief = beliefs[i]
            
            # Prediction error at this layer
            error, _ = layer.compute_prediction_error(current_input, belief)
            
            # Precision-weighted squared error
            precision = F.softplus(layer.precision)
            layer_fe = 0.5 * (error.pow(2) * precision).sum(dim=-1)
            
            # Prior mismatch
            prior_var = F.softplus(layer.prior_variance)
            prior_fe = 0.5 * ((belief - layer.prior_mean).pow(2) / prior_var).sum(dim=-1)
            
            layer_total = (layer_fe + prior_fe).mean()
            components[f'layer_{i}_fe'] = layer_total
            total_fe = total_fe + layer_total
            
            # Prepare input for next layer
            current_input = belief
        
        components['total_free_energy'] = total_fe
        return total_fe, components
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Full forward pass: encode, decode, compute free energy.
        
        Returns:
            reconstruction: Reconstructed input
            z: Top-level latent representation
            metrics: Dictionary of free energy components
        """
        z, beliefs = self.encode(x)
        reconstruction = self.decode(z, beliefs)
        total_fe, components = self.compute_total_free_energy(x, beliefs, reconstruction)
        
        return reconstruction, z, components
