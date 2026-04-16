"""
Knowledge Distillation utilities for Tiny GENIE.

Implements loss functions for distilling knowledge from Teacher to Student models:
- KL divergence on token logits (with temperature)
- MSE on feature maps
- Combined loss: α*CE(hard) + β*KL(soft) + γ*MSE(features)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenizerDistillationLoss(nn.Module):
    """
    Knowledge Distillation loss for Video Tokenizer.
    
    Loss components:
    1. Hard target: Reconstruction MSE on decoded frames
    2. Feature MSE: Intermediate encoder/decoder features must match
    """
    
    def __init__(
        self,
        alpha: float = 0.7,  # Weight for hard reconstruction loss
        gamma: float = 0.3,  # Weight for feature matching
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self,
        student_recon: torch.Tensor,
        teacher_recon: torch.Tensor,
        target_frames: torch.Tensor,
        student_features: list = None,
        teacher_features: list = None,
    ) -> torch.Tensor:
        """
        Args:
            student_recon: Student reconstruction (B, 3, 64, 64)
            teacher_recon: Teacher reconstruction (B, 3, 64, 64)
            target_frames: Ground truth frames (B, 3, 64, 64)
            student_features: List of intermediate feature maps from student
            teacher_features: List of intermediate feature maps from teacher
        
        Returns:
            loss: Combined distillation loss
        """
        # Hard target: reconstruction MSE
        hard_loss = self.mse_loss(student_recon, target_frames)
        
        # Feature matching loss (if provided)
        feature_loss = 0.0
        if student_features is not None and teacher_features is not None:
            feature_loss = sum(
                self.mse_loss(s, t.detach())
                for s, t in zip(student_features, teacher_features)
            ) / len(student_features)
        
        # Combined loss
        loss = self.alpha * hard_loss + self.gamma * feature_loss
        
        return loss


class DynamicsDistillationLoss(nn.Module):
    """
    Knowledge Distillation loss for Dynamics Model (main focus).
    
    The dynamics model predicts next frame tokens. Student learns from:
    1. Hard target: Ground truth token indices (CE loss)
    2. Soft target: Teacher token logits (KL divergence with temperature)
    3. Feature matching: Intermediate transformer layer outputs
    
    Combined loss: α*CE(hard) + β*KL(soft) + γ*MSE(features)
    """
    
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.5,
        gamma: float = 0.2,
        temperature: float = 4.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.temperature = temperature
        
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target_tokens: torch.LongTensor,
        student_mask: torch.BoolTensor,
        student_features: list = None,
        teacher_features: list = None,
    ) -> dict:
        """
        Args:
            student_logits: Predicted token logits from student (B*seq_len, num_tokens)
            teacher_logits: Predicted token logits from teacher (B*seq_len, num_tokens)
            target_tokens: Ground truth tokens (B*seq_len,)
            student_mask: Which positions to compute loss on (B*seq_len,) - from MaskGIT training
            student_features: List of intermediate feature maps from student
            teacher_features: List of intermediate feature maps from teacher
        
        Returns:
            dict with loss components:
                - "total": Combined loss
                - "ce": Hard target loss
                - "kl": KL divergence loss
                - "feature": Feature matching loss
        """
        # Only compute loss on masked positions (MaskGIT training)
        masked_student_logits = student_logits[student_mask]
        masked_teacher_logits = teacher_logits[student_mask]
        masked_targets = target_tokens[student_mask]
        
        # Hard target: Cross-entropy on ground truth tokens
        ce_loss = self.ce_loss(masked_student_logits, masked_targets)
        
        # Soft target: KL divergence between teacher and student distributions
        # Temperature scaling: higher T = softer distribution
        student_probs = F.log_softmax(masked_student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(masked_teacher_logits / self.temperature, dim=1)
        kl_loss = F.kl_div(student_probs, teacher_probs, reduction='mean')
        
        # Feature matching loss
        feature_loss = torch.tensor(0.0, device=student_logits.device)
        if student_features is not None and teacher_features is not None:
            feature_loss = sum(
                self.mse_loss(s.detach(), t.detach())
                for s, t in zip(student_features, teacher_features)
            ) / len(student_features)
        
        # Combined loss
        total_loss = self.alpha * ce_loss + self.beta * kl_loss + self.gamma * feature_loss
        
        return {
            "total": total_loss,
            "ce": ce_loss.detach(),
            "kl": kl_loss.detach(),
            "feature": feature_loss.detach() if isinstance(feature_loss, torch.Tensor) else feature_loss,
        }


class LAMDistillationLoss(nn.Module):
    """
    Knowledge Distillation loss for Latent Action Model.
    
    LAM learns discrete action codes. Since we keep the same architecture,
    this loss encourages the student LAM to mimic teacher's action predictions.
    
    Components:
    1. Action logits matching (KL divergence)
    2. Reconstruction MSE matching
    """
    
    def __init__(
        self,
        beta: float = 0.6,
        gamma: float = 0.4,
        temperature: float = 2.0,
    ):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.temperature = temperature
        self.mse_loss = nn.MSELoss()
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_recon: torch.Tensor,
        teacher_recon: torch.Tensor,
        target_frames: torch.Tensor,
    ) -> dict:
        """
        Args:
            student_logits: Student action logits (B, num_actions)
            teacher_logits: Teacher action logits (B, num_actions)
            student_recon: Student frame reconstruction (B, 3, 64, 64)
            teacher_recon: Teacher frame reconstruction (B, 3, 64, 64)
            target_frames: Ground truth frames (B, 3, 64, 64)
        
        Returns:
            dict with loss components
        """
        # KL divergence on action logits
        student_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        kl_loss = F.kl_div(student_probs, teacher_probs, reduction='mean')
        
        # Reconstruction matching
        recon_loss = self.mse_loss(student_recon, teacher_recon)
        
        # Combined loss
        total_loss = self.beta * kl_loss + self.gamma * recon_loss
        
        return {
            "total": total_loss,
            "kl": kl_loss.detach(),
            "recon": recon_loss.detach(),
        }


class CombinedDistillationLoss(nn.Module):
    """
    Unified loss for training all 3 components jointly with KD.
    
    Used when training student models with all components together.
    """
    
    def __init__(
        self,
        tokenizer_weight: float = 0.1,
        lam_weight: float = 0.3,
        dynamics_weight: float = 0.6,
        **kwargs
    ):
        super().__init__()
        self.tokenizer_weight = tokenizer_weight
        self.lam_weight = lam_weight
        self.dynamics_weight = dynamics_weight
        
        self.tokenizer_loss = TokenizerDistillationLoss(
            alpha=kwargs.get('tokenizer_alpha', 0.7),
            gamma=kwargs.get('tokenizer_gamma', 0.3),
        )
        self.lam_loss = LAMDistillationLoss(
            beta=kwargs.get('lam_beta', 0.6),
            gamma=kwargs.get('lam_gamma', 0.4),
            temperature=kwargs.get('lam_temperature', 2.0),
        )
        self.dynamics_loss = DynamicsDistillationLoss(
            alpha=kwargs.get('dynamics_alpha', 0.3),
            beta=kwargs.get('dynamics_beta', 0.5),
            gamma=kwargs.get('dynamics_gamma', 0.2),
            temperature=kwargs.get('dynamics_temperature', 4.0),
        )
    
    def forward(self, losses_dict: dict) -> torch.Tensor:
        """
        Args:
            losses_dict: Dictionary with keys like "tokenizer_loss", "lam_loss", "dynamics_loss"
        
        Returns:
            weighted sum of all losses
        """
        total = 0.0
        
        if "tokenizer_loss" in losses_dict:
            total += self.tokenizer_weight * losses_dict["tokenizer_loss"]
        
        if "lam_loss" in losses_dict:
            total += self.lam_weight * losses_dict["lam_loss"]
        
        if "dynamics_loss" in losses_dict:
            total += self.dynamics_weight * losses_dict["dynamics_loss"]
        
        return total


# Utility functions

def soft_target_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """
    KL divergence between student and teacher logits with temperature scaling.
    
    Higher temperature = softer targets = more information transfer
    
    Args:
        student_logits: (B, num_classes) or (B, seq_len, num_classes)
        teacher_logits: same shape
        temperature: softening temperature
    
    Returns:
        KL divergence scalar
    """
    student_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student_probs, teacher_probs, reduction='mean')


def feature_matching_loss(
    student_features: list,
    teacher_features: list,
    reduction: str = 'mean',
) -> torch.Tensor:
    """
    MSE between intermediate feature representations.
    
    Args:
        student_features: List of intermediate layer outputs
        teacher_features: List of intermediate layer outputs (same structure)
        reduction: 'mean' or 'sum'
    
    Returns:
        MSE loss
    """
    mse = nn.MSELoss(reduction=reduction)
    losses = [
        mse(s, t.detach())
        for s, t in zip(student_features, teacher_features)
    ]
    return sum(losses) / len(losses) if losses else torch.tensor(0.0)


# Quick test
if __name__ == "__main__":
    print("Testing Distillation Losses...")
    
    # Test Dynamics Loss
    print("\n1. DynamicsDistillationLoss")
    dynamics_loss = DynamicsDistillationLoss(alpha=0.3, beta=0.5, gamma=0.2)
    
    B, seq_len, num_tokens = 4, 256, 512
    student_logits = torch.randn(B * seq_len, num_tokens)
    teacher_logits = torch.randn(B * seq_len, num_tokens)
    target_tokens = torch.randint(0, num_tokens, (B * seq_len,))
    mask = torch.rand(B * seq_len) > 0.5
    
    loss_dict = dynamics_loss(
        student_logits, teacher_logits, target_tokens, mask
    )
    print(f"  Total loss: {loss_dict['total'].item():.4f}")
    print(f"  CE loss: {loss_dict['ce'].item():.4f}")
    print(f"  KL loss: {loss_dict['kl'].item():.4f}")
    
    print("\nDistillation losses ready! ✅")
