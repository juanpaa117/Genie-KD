#!/usr/bin/env python3
"""
Verification script: Asegura que los 3 componentes existen y funcionan.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import torch
import torch.nn.functional as F

print("\n" + "="*60)
print("🧪 COMPONENT VERIFICATION")
print("="*60)

# 1. Verificar Dataset
print("\n1️⃣ DATASET")
print("-" * 60)
try:
    from genie.data import SingleFrameMovingMNISTDataset, MovingMNISTDataset, get_moving_mnist_loaders
    print("✅ Imports successful")
    
    # Single frame
    dataset_sf = SingleFrameMovingMNISTDataset(
        data_dir="data/moving_mnist",
        split="train",
        download=True
    )
    print(f"✅ Single Frame Dataset: {len(dataset_sf)} frames")
    
    # Sequence
    dataset_seq = MovingMNISTDataset(
        data_dir="data/moving_mnist",
        seq_len=8,
        split="train",
        download=False
    )
    print(f"✅ Sequence Dataset: {len(dataset_seq)} sequences")
    
except Exception as e:
    print(f"❌ Dataset error: {e}")
    sys.exit(1)

# 2. Verificar VideoTokenizer
print("\n2️⃣ VIDEO TOKENIZER")
print("-" * 60)
try:
    from genie.models import VideoTokenizer, count_parameters
    from configs.tiny_genie import get_tiny_genie_config
    
    config = get_tiny_genie_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = VideoTokenizer(
        in_channels=config.tokenizer_teacher.in_channels,
        hidden_dim=config.tokenizer_teacher.hidden_dim,
        latent_dim=config.tokenizer_teacher.latent_dim,
        num_codes=config.tokenizer_teacher.num_codes,
        commitment_cost=config.tokenizer_teacher.commitment_cost,
    ).to(device)
    
    params, param_str = count_parameters(tokenizer)
    print(f"✅ Tokenizer created: {param_str} params")
    
    # Test forward
    sample = dataset_sf[0].unsqueeze(0).to(device)
    recon, vq_loss, indices = tokenizer(sample)
    print(f"✅ Forward pass OK: recon shape={recon.shape}, vq_loss={vq_loss:.4f}")
    print(f"   Unique codes: {indices.unique().shape[0]}/{tokenizer.num_codes}")
    
except Exception as e:
    print(f"❌ Tokenizer error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. Verificar LatentActionModel
print("\n3️⃣ LATENT ACTION MODEL")
print("-" * 60)
try:
    from genie.models import LatentActionModel
    
    lam = LatentActionModel(
        num_actions=config.lam_teacher.num_actions,
        action_dim=config.lam_teacher.action_dim,
        hidden_dim=config.lam_teacher.hidden_dim,
        commitment_cost=config.lam_teacher.commitment_cost,
    ).to(device)
    
    params, param_str = count_parameters(lam)
    print(f"✅ LAM created: {param_str} params")
    
    # Test forward
    frame_t = dataset_sf[0].unsqueeze(0).to(device)
    frame_t1 = dataset_sf[1].unsqueeze(0).to(device)
    
    recon, action_indices, vq_loss = lam(frame_t, frame_t1)
    print(f"✅ Forward pass OK: recon shape={recon.shape}, vq_loss={vq_loss:.4f}")
    print(f"   Actions used: {action_indices.unique().shape[0]}/{config.lam_teacher.num_actions}")
    
except Exception as e:
    print(f"❌ LAM error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. Verificar DynamicsModel
print("\n4️⃣ DYNAMICS MODEL")
print("-" * 60)
try:
    from genie.models import DynamicsModel
    
    dynamics = DynamicsModel(
        num_tokens=config.tokenizer_teacher.num_codes,
        num_actions=config.lam_teacher.num_actions,
        action_dim=config.lam_teacher.action_dim,
        hidden_dim=config.dynamics_teacher.hidden_dim,
        num_heads=config.dynamics_teacher.num_heads,
        num_layers=config.dynamics_teacher.num_layers,
    ).to(device)
    
    params, param_str = count_parameters(dynamics)
    print(f"✅ Dynamics created: {param_str} params")
    
    # Test forward
    tokenizer.eval()
    with torch.no_grad():
        # Get token indices
        frame_t = dataset_sf[0].unsqueeze(0).to(device)
        frame_t1 = dataset_sf[1].unsqueeze(0).to(device)
        
        _, _, token_t = tokenizer(frame_t)
        _, _, token_t1 = tokenizer(frame_t1)
        
        # Flatten tokens: (B, H, W) -> (B, H*W)
        token_t = token_t.flatten(1)
        token_t1 = token_t1.flatten(1)
        
    action_emb = lam.get_action_embedding(action_indices)
    loss = dynamics(token_t, action_emb, token_t1, mask_ratio=0.75)
    
    print(f"✅ Forward pass OK: loss={loss:.4f}")
    
except Exception as e:
    print(f"❌ Dynamics error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Summary
print("\n" + "="*60)
print("✅ ALL COMPONENTS VERIFIED SUCCESSFULLY!")
print("="*60)
print(f"\n📊 Summary:")
print(f"   Dataset: OK ({len(dataset_sf)} frames, {len(dataset_seq)} sequences)")
print(f"   Tokenizer: OK ({params} params)")
print(f"   LAM: OK")
print(f"   Dynamics: OK")
print(f"\n🎯 Ready for training!")
print("="*60 + "\n")
