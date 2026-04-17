#!/usr/bin/env python3
"""
Simple local tokenizer training script.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Train the simple tokenizer on Moving MNIST")
parser.add_argument("--data_dir", type=str, default="data/moving_mnist")
parser.add_argument("--checkpoint_path", type=str, default="checkpoints/tokenizer_test.pt")
parser.add_argument("--batch_size", type=int, default=12)
parser.add_argument("--num_steps", type=int, default=1000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()

print("\n" + "=" * 60)
print("🎓 TOKENIZER TRAINING")
print("=" * 60)

# Setup
from genie.data import SingleFrameMovingMNISTDataset
from genie.models import VideoTokenizer, count_parameters
from configs.tiny_genie import get_tiny_genie_config

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

config = get_tiny_genie_config()

# Dataset
print("\n📦 Loading dataset...")
dataset = SingleFrameMovingMNISTDataset(
    data_dir=args.data_dir,
    split="train",
    download=args.download,
)
print(f"✅ Dataset: {len(dataset)} frames")

# DataLoader (SIMPLE - no num_workers, small batch)
loader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
)
print(f"✅ DataLoader: {len(loader)} batches")

# Model
print("\n🧠 Creating model...")
tokenizer = VideoTokenizer(
    in_channels=config.tokenizer_teacher.in_channels,
    hidden_dim=config.tokenizer_teacher.hidden_dim,
    latent_dim=config.tokenizer_teacher.latent_dim,
    num_codes=config.tokenizer_teacher.num_codes,
    commitment_cost=config.tokenizer_teacher.commitment_cost,
).to(device)

params, param_str = count_parameters(tokenizer)
print(f"✅ Tokenizer: {param_str}")

# Optimizer
optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=config.tokenizer_teacher.lr)

# Training
print("\n🚀 Training...")
tokenizer.train()

num_steps = args.num_steps
log_every = args.log_every

for step in tqdm(range(num_steps), desc="Training"):
    # Sample batch
    batch_idx = (step % len(loader))
    if batch_idx == 0:
        loader_iter = iter(loader)
    
    frames = next(loader_iter).to(device)
    
    # Forward
    recon, vq_loss, indices = tokenizer(frames)
    recon_loss = F.mse_loss(recon, frames)
    loss = recon_loss + vq_loss
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Log
    if (step + 1) % log_every == 0:
        unique_codes = indices.unique().shape[0]
        print(f"\nStep {step+1}: recon={recon_loss:.4f}, vq={vq_loss:.4f}, codes={unique_codes}/{tokenizer.num_codes}")

print("\n✅ Training complete!")
print(f"\n💾 Saving checkpoint...")

os.makedirs("checkpoints", exist_ok=True)
ckpt_path = args.checkpoint_path
torch.save(
    {
        "step": num_steps,
        "model_state_dict": tokenizer.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    },
    ckpt_path,
)
print(f"✅ Saved to: {ckpt_path}")

print("\n" + "="*60)
print("🎉 TOKENIZER TRAINING COMPLETE")
print("="*60 + "\n")
