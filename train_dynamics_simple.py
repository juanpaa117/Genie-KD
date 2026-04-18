#!/usr/bin/env python3
"""
Simple local LAM + Dynamics training script.
Requires: tokenizer_test.pt from train_tokenizer_simple.py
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

parser = argparse.ArgumentParser(description="Train the simple LAM + dynamics models")
parser.add_argument("--data_dir", type=str, default="data/moving_mnist")
parser.add_argument("--tokenizer_ckpt", type=str, default="checkpoints/tokenizer_test.pt")
parser.add_argument("--lam_ckpt", type=str, default="checkpoints/lam_test.pt")
parser.add_argument("--dynamics_ckpt", type=str, default="checkpoints/dynamics_test.pt")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--num_steps", type=int, default=1000)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()

print("\n" + "=" * 60)
print("🎓 LAM + DYNAMICS TRAINING")
print("=" * 60)

# Setup
from genie.data import MovingMNISTDataset
from genie.models import VideoTokenizer, LatentActionModel, DynamicsModel, count_parameters
from configs.tiny_genie import get_tiny_genie_config

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

config = get_tiny_genie_config()

# Load pre-trained tokenizer
print("\n📦 Loading tokenizer...")
tokenizer = VideoTokenizer(
    in_channels=config.tokenizer_teacher.in_channels,
    hidden_dim=config.tokenizer_teacher.hidden_dim,
    latent_dim=config.tokenizer_teacher.latent_dim,
    num_codes=config.tokenizer_teacher.num_codes,
    commitment_cost=config.tokenizer_teacher.commitment_cost,
).to(device)

try:
    checkpoint = torch.load(args.tokenizer_ckpt, map_location=device, weights_only=False)
    tokenizer.load_state_dict(checkpoint["model_state_dict"])
    print("✅ Tokenizer loaded from checkpoint")
except FileNotFoundError:
    print("⚠️ No checkpoint found. Run train_tokenizer_simple.py first!")
    sys.exit(1)

tokenizer.eval()
for param in tokenizer.parameters():
    param.requires_grad = False

# Dataset
print("\n📦 Loading dataset...")
dataset = MovingMNISTDataset(
    data_dir=args.data_dir,
    seq_len=8,
    split="train",
    download=args.download,
)
print(f"✅ Dataset: {len(dataset)} sequences")

# DataLoader
loader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
)
print(f"✅ DataLoader: {len(loader)} batches")

# Models
print("\n🧠 Creating models...")
lam = LatentActionModel(
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.lam_teacher.hidden_dim,
    commitment_cost=config.lam_teacher.commitment_cost,
).to(device)

dynamics = DynamicsModel(
    num_tokens=config.tokenizer_teacher.num_codes,
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.dynamics_teacher.hidden_dim,
    num_heads=config.dynamics_teacher.num_heads,
    num_layers=config.dynamics_teacher.num_layers,
).to(device)

lam_params, lam_str = count_parameters(lam)
dyn_params, dyn_str = count_parameters(dynamics)
print(f"✅ LAM: {lam_str}")
print(f"✅ Dynamics: {dyn_str}")

# Optimizer
optimizer = torch.optim.AdamW(
    list(lam.parameters()) + list(dynamics.parameters()),
    lr=config.dynamics_teacher.lr
)

# Training
print("\n🚀 Training...")
lam.train()
dynamics.train()

num_steps = args.num_steps
log_every = args.log_every

for step in tqdm(range(num_steps), desc="Training"):
    # 1. Muestreo del batch
    batch_idx = step % len(loader)
    if batch_idx == 0:
        loader_iter = iter(loader)
    
    frames = next(loader_iter).to(device) 
    B, seq_len = frames.shape[0], frames.shape[1]
    
    # 2. Encoding (con limpieza de memoria inmediata)
    with torch.no_grad():
        frame_tokens = []
        for t in range(seq_len):
            # Cambiamos el nombre aquí para evitar confusiones
            tokens = tokenizer.encode(frames[:, t])
            frame_tokens.append(tokens)
        frame_tokens = torch.stack(frame_tokens, dim=1) 
    
    # Preparar datos para LAM y Dynamics
    frame_t_raw = frames[:, :-1].reshape(-1, 3, 64, 64)
    frame_t1_raw = frames[:, 1:].reshape(-1, 3, 64, 64)
    frame_t_tokens_flat = frame_tokens[:, :-1].reshape(B * (seq_len - 1), -1)
    frame_t1_tokens_flat = frame_tokens[:, 1:].reshape(B * (seq_len - 1), -1)
    
    # --- LAM FORWARD ---
    # Aquí es donde se define 'action_indices'
    recon, action_indices, vq_loss = lam(frame_t_raw, frame_t1_raw)
    lam_recon_loss = F.mse_loss(recon, frame_t1_raw)
    lam_loss = lam_recon_loss + vq_loss
    
    # --- DYNAMICS FORWARD ---
    # Importante: bajamos el mask_ratio para que no sea tan borroso al inicio
    action_emb = lam.get_action_embedding(action_indices)
    dyn_loss = dynamics(frame_t_tokens_flat, action_emb, frame_t1_tokens_flat, mask_ratio=0.15)
    
    # Pérdida Total
    total_loss = lam_loss + dyn_loss
    
    # --- BACKWARD (CON PROTECCIÓN CONTRA EXPLOSIONES) ---
    optimizer.zero_grad()
    total_loss.backward()
    
    # RECORTE DE GRADIENTES: Esto evita que el entrenamiento se vuelva loco (NaN)
    torch.nn.utils.clip_grad_norm_(lam.parameters(), max_norm=1.0)
    torch.nn.utils.clip_grad_norm_(dynamics.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    # 3. LIMPIEZA DE MEMORIA (Vital para pasos altos en Colab)
    if step % 100 == 0:
        # Borramos tensores pesados que ya no usamos en este paso
        del total_loss, lam_loss, dyn_loss, recon, action_indices, action_emb
        torch.cuda.empty_cache()

    # Log con información de acciones únicas
    if (step + 1) % log_every == 0:
        # Aquí verificamos si el LAM está colapsado o no
        # (Usamos .detach() para no interferir con la memoria)
        with torch.no_grad():
            _, act_idx_test, _ = lam(frame_t_raw[:1], frame_t1_raw[:1])
            unique_acts = len(torch.unique(act_idx_test))
        print(f"\nStep {step+1}: LAM={lam_recon_loss:.4f}, Dyn={dyn_loss:.4f}, Acciones Usadas={unique_acts}")

print("\n✅ Training complete!")

# Save checkpoints
print(f"\n💾 Saving checkpoints...")
os.makedirs("checkpoints", exist_ok=True)

lam_path = args.lam_ckpt
dyn_path = args.dynamics_ckpt

torch.save(
    {
        "step": num_steps,
        "model_state_dict": lam.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    },
    lam_path,
)
torch.save(
    {
        "step": num_steps,
        "model_state_dict": dynamics.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    },
    dyn_path,
)

print(f"✅ Saved LAM to: {lam_path}")
print(f"✅ Saved Dynamics to: {dyn_path}")

print("\n" + "="*60)
print("🎉 LAM + DYNAMICS TRAINING COMPLETE")
print("="*60 + "\n")
