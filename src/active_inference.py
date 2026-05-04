"""
Active Inference Controller for PCAI
=====================================
Implements active inference: selecting actions to minimize expected free energy.

Key Innovation: The system can take "actions" that modify its input to reduce
prediction error, implementing a form of curiosity-driven exploration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Callable
from .predictive_coding import HierarchicalPredictiveCoder


class ActiveInferenceController(nn.Module):
    """
    Active inference module that selects actions to minimize expected free energy.
    
    Unlike reinforcement learning (maximize reward), active inference minimizes
    expected surprise (free energy) under the agent's generative model.
    
    This creates intrinsically motivated behavior: the agent seeks states that
    are both predictable (low ambiguity) and match its preferences (priors).
    """
    
    def __init__(
        self,
        pc_model: HierarchicalPredictiveCoder,
        action_dim: int,
        state_dim: int,
        hidden_dim: int = 64,
        planning_horizon: int = 5,
        n_samples: int = 10,
        temperature: float = 0.1
    ):
        super().__init__()
        
        self.pc_model = pc_model
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.planning_horizon = planning_horizon
        self.n_samples = n_samples
        self.temperature = temperature
        
        # Policy network: maps beliefs to action distributions
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and log_var
        )
        
        # Transition model: predicts next state given current state and action
        self.transition_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )
        
        # Preference distribution (what states does the agent prefer?)
        self.preferred_states = nn.Parameter(torch.randn(1, state_dim) * 0.5)
        
    def sample_actions(self, belief: torch.Tensor, n_samples: int) -> torch.Tensor:
        """Sample actions from policy given current belief."""
        batch_size = belief.shape[0]
        
        # Repeat belief for each sample
        belief_repeated = belief.unsqueeze(1).repeat(1, n_samples, 1)
        belief_flat = belief_repeated.view(batch_size * n_samples, -1)
        
        # Get policy parameters
        policy_params = self.policy_net(belief_flat)
        action_mean = policy_params[:, :self.action_dim]
        action_logvar = policy_params[:, self.action_dim:]
        
        # Sample using reparameterization
        std = torch.exp(0.5 * action_logvar)
        noise = torch.randn_like(std)
        actions = action_mean + std * noise
        
        # Reshape back
        actions = actions.view(batch_size, n_samples, self.action_dim)
        
        return actions
    
    def predict_trajectory(
        self,
        initial_state: torch.Tensor,
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict state trajectory given initial state and sequence of actions.
        
        Uses the learned transition model to roll out predictions.
        """
        batch_size, n_samples, _ = actions.shape
        device = initial_state.device
        
        states = [initial_state.unsqueeze(1).repeat(1, n_samples, 1)]
        current_state = states[0]
        
        for t in range(self.planning_horizon):
            action_t = actions[:, t:t+1, :] if t < actions.shape[1] else actions[:, -1:, :]
            
            # Concatenate state and action
            state_action = torch.cat([current_state, action_t], dim=-1)
            
            # Predict next state
            next_state = current_state + self.transition_net(state_action)
            states.append(next_state)
            current_state = next_state
        
        # Return all states (including initial)
        return torch.stack(states, dim=1)  # [batch, horizon+1, samples, state_dim]
    
    def compute_expected_free_energy(
        self,
        predicted_states: torch.Tensor,
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute expected free energy (EFE) for predicted trajectories.
        
        EFE = Expected divergence from preferences + Ambiguity
        
        G = E_q(s|h)[D_KL(q(s|h) || p(s))] - E_q(s|h)[H(q(o|s))]
        
        Simplified: preference mismatch + prediction uncertainty
        """
        batch_size, horizon, n_samples, _ = predicted_states.shape
        
        # Preference divergence (how far from preferred states?)
        preference_error = (predicted_states - self.preferred_states.unsqueeze(0)).pow(2)
        preference_divergence = preference_error.mean(dim=[2, 3])  # Average over samples and state dims
        
        # Accumulate over horizon with discount
        time_weights = torch.linspace(1.0, 0.5, horizon, device=predicted_states.device)
        discounted_pref = (preference_divergence * time_weights.unsqueeze(0)).sum(dim=1)
        
        # Action complexity (penalize surprising actions)
        action_complexity = actions.pow(2).mean(dim=[1, 2])
        
        # Total EFE
        efe = discounted_pref + 0.1 * action_complexity
        
        return efe
    
    def select_action(
        self,
        belief: torch.Tensor,
        current_state: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Select action by minimizing expected free energy.
        
        Uses sampling-based planning: evaluate multiple action sequences
        and select the one with lowest EFE.
        """
        batch_size = belief.shape[0]
        
        # Sample candidate action sequences
        actions = self.sample_actions(belief, self.n_samples)
        
        # Predict outcomes
        predicted_states = self.predict_trajectory(current_state, actions)
        
        # Evaluate each sequence
        efe = self.compute_expected_free_energy(predicted_states, actions)
        
        # Convert EFE to probabilities (lower EFE = higher probability)
        weights = F.softmax(-efe / self.temperature, dim=1)
        
        # Sample action sequence according to EFE weights
        indices = torch.multinomial(weights, 1).squeeze(1)
        batch_indices = torch.arange(batch_size, device=belief.device)
        
        selected_actions = actions[batch_indices, indices]
        
        # Extract first action from sequence (receding horizon)
        selected_action = selected_actions[:, 0]
        
        metrics = {
            'expected_free_energy': efe.mean().item(),
            'min_efe': efe.min().item(),
            'action_entropy': -(weights * torch.log(weights + 1e-10)).sum(dim=1).mean().item()
        }
        
        return selected_action, metrics
    
    def update_preferences(self, target_states: torch.Tensor):
        """Update preference distribution toward target states."""
        with torch.no_grad():
            moving_avg = 0.9
            self.preferred_states.data = (
                moving_avg * self.preferred_states.data + 
                (1 - moving_avg) * target_states.mean(dim=0, keepdim=True)
            )
    
    def forward(
        self,
        belief: torch.Tensor,
        current_state: torch.Tensor,
        return_all: bool = False
    ) -> Tuple[torch.Tensor, dict]:
        """
        Full active inference step.
        
        Returns selected action and diagnostic metrics.
        """
        action, metrics = self.select_action(belief, current_state)
        
        if return_all:
            # Also return full planning information
            actions = self.sample_actions(belief, self.n_samples)
            predicted_states = self.predict_trajectory(current_state, actions)
            efe = self.compute_expected_free_energy(predicted_states, actions)
            metrics['all_efe'] = efe
            metrics['preferred_states'] = self.preferred_states
        
        return action, metrics


class CuriosityDrivenExplorer(ActiveInferenceController):
    """
    Extension of active inference with explicit curiosity drive.
    
    The agent is motivated to visit states where it has high prediction error
    (but not too high - just "learnable" surprises).
    
    This implements the "learning progress" hypothesis of curiosity.
    """
    
    def __init__(
        self,
        pc_model: HierarchicalPredictiveCoder,
        action_dim: int,
        state_dim: int,
        **kwargs
    ):
        super().__init__(pc_model, action_dim, state_dim, **kwargs)
        
        # Track prediction errors over time
        self.register_buffer('error_history', torch.zeros(100))
        self.error_idx = 0
        
        # Curiosity weight (how much to seek novel states)
        self.curiosity_weight = nn.Parameter(torch.tensor(0.5))
        
    def compute_curiosity_bonus(
        self,
        predicted_states: torch.Tensor,
        actual_next_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute curiosity bonus based on prediction error.
        
        High error = novel state = high curiosity bonus
        But normalize by recent error history to avoid noise.
        """
        prediction_error = (predicted_states - actual_next_state).pow(2).mean(dim=-1)
        
        # Update error history
        with torch.no_grad():
            self.error_history[self.error_idx] = prediction_error.mean()
            self.error_idx = (self.error_idx + 1) % len(self.error_history)
        
        # Normalize by recent error
        recent_error = self.error_history.mean() + 1e-6
        normalized_error = prediction_error / recent_error
        
        # Curiosity is highest for "medium" surprises (not too easy, not too hard)
        curiosity_bonus = normalized_error * torch.exp(-normalized_error)
        
        return curiosity_bonus
    
    def compute_expected_free_energy(
        self,
        predicted_states: torch.Tensor,
        actions: torch.Tensor,
        actual_next_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        EFE with curiosity bonus.
        
        G_total = G_standard - η * curiosity
        """
        base_efe = super().compute_expected_free_energy(predicted_states, actions)
        
        # Add curiosity term (negative because we want to maximize curiosity)
        if actual_next_state is not None:
            # Use most recent prediction for curiosity
            final_predictions = predicted_states[:, -1, :, :]
            curiosity = self.compute_curiosity_bonus(final_predictions, actual_next_state)
            curiosity_term = -self.curiosity_weight * curiosity.mean(dim=1)
            base_efe = base_efe + curiosity_term
        
        return base_efe
