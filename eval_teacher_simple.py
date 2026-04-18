#!/usr/bin/env python3
"""
Evaluate the simple teacher checkpoints on Moving MNIST.

Checks:
1. Tokenizer reconstruction quality on single frames.
2. Next-frame prediction quality using tokenizer + LAM + dynamics.

Saves side-by-side images for quick visual inspection.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from configs.tiny_genie import get_tiny_genie_config
from genie.data import MovingMNISTDataset, SingleFrameMovingMNISTDataset
from genie.models import DynamicsModel, LatentActionModel, VideoTokenizer


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a CHW or BCHW tensor in [0, 1] to uint8 HWC image."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    image = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (image * 255).astype(np.uint8)


def save_triptych(images: list[np.ndarray], path: str) -> None:
    """Save images concatenated horizontally."""
    canvas = np.concatenate(images, axis=1)
    Image.fromarray(canvas).save(path)


def append_line(path: str, text: str) -> None:
    """Append a line to a plain text report."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def load_models(device: str, ckpt_dir: str):
    """Load tokenizer, LAM, and dynamics checkpoints."""
    config = get_tiny_genie_config()

    tokenizer = VideoTokenizer(
        in_channels=config.tokenizer_teacher.in_channels,
        hidden_dim=config.tokenizer_teacher.hidden_dim,
        latent_dim=config.tokenizer_teacher.latent_dim,
        num_codes=config.tokenizer_teacher.num_codes,
        commitment_cost=config.tokenizer_teacher.commitment_cost,
    ).to(device)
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

    tokenizer_ckpt = torch.load(
        os.path.join(ckpt_dir, "tokenizer_test.pt"),
        map_location=device,
        weights_only=False,
    )
    lam_ckpt = torch.load(
        os.path.join(ckpt_dir, "lam_teacher_final.pt"),
        map_location=device,
        weights_only=False,
    )
    dynamics_ckpt = torch.load(
        os.path.join(ckpt_dir, "dynamics_teacher_final.pt"),
        map_location=device,
        weights_only=False,
    )

    tokenizer.load_state_dict(tokenizer_ckpt["model_state_dict"])
    lam.load_state_dict(lam_ckpt["model_state_dict"])
    dynamics.load_state_dict(dynamics_ckpt["model_state_dict"])

    tokenizer.eval()
    lam.eval()
    dynamics.eval()

    return tokenizer, lam, dynamics


@torch.no_grad()
def evaluate_tokenizer(tokenizer, dataset, device: str, output_dir: str, num_samples: int):
    """Evaluate tokenizer reconstruction quality."""
    losses = []

    token_counts = []

    for idx in range(num_samples):
        frame = dataset[idx].unsqueeze(0).to(device)
        recon, vq_loss, indices = tokenizer(frame)
        recon_loss = F.mse_loss(recon, frame).item()
        losses.append(recon_loss)
        token_counts.append(indices.unique().shape[0])

        out_path = os.path.join(output_dir, f"tokenizer_{idx:03d}.png")
        save_triptych(
            [
                tensor_to_image(frame),
                tensor_to_image(recon),
            ],
            out_path,
        )

        print(
            f"Tokenizer sample {idx}: "
            f"recon={recon_loss:.4f}, "
            f"vq={vq_loss.item():.4f}, "
            f"codes={indices.unique().shape[0]}/{tokenizer.num_codes}"
        )

    avg_loss = float(np.mean(losses)) if losses else 0.0
    avg_codes = float(np.mean(token_counts)) if token_counts else 0.0
    print(f"\nTokenizer avg recon loss over {num_samples} samples: {avg_loss:.4f}")
    print(f"Tokenizer avg unique codes over {num_samples} samples: {avg_codes:.2f}")
    return {
        "avg_recon_loss": avg_loss,
        "avg_unique_codes": avg_codes,
    }


@torch.no_grad()
def evaluate_dynamics(tokenizer, lam, dynamics, dataset, device: str, output_dir: str, num_samples: int):
    """Evaluate next-frame prediction quality."""
    pred_losses = []

    for idx in range(num_samples):
        sequence = dataset[idx].to(device)
        frame_t = sequence[0].unsqueeze(0)
        frame_t1 = sequence[1].unsqueeze(0)
        
        _, action_indices, _, _ = lam(frame_t, frame_t1) 
        action_emb = lam.get_action_embedding(action_indices)


        tokens_t = tokenizer.encode(frame_t).flatten(1)
        predicted_tokens = dynamics.generate(tokens_t, action_emb, num_steps=8, temperature=1.0)
        predicted_tokens = predicted_tokens.view(1, *tokenizer.encode(frame_t).shape[1:])
        predicted_frame = tokenizer.decode(predicted_tokens)

        pred_loss = F.mse_loss(predicted_frame, frame_t1).item()
        pred_losses.append(pred_loss)

        out_path = os.path.join(output_dir, f"dynamics_{idx:03d}.png")
        save_triptych(
            [
                tensor_to_image(frame_t),
                tensor_to_image(frame_t1),
                tensor_to_image(predicted_frame),
            ],
            out_path,
        )

        print(
            f"Dynamics sample {idx}: "
            f"action={action_indices.item()}, "
            f"pred_mse={pred_loss:.4f}"
        )

    avg_loss = float(np.mean(pred_losses)) if pred_losses else 0.0
    print(f"\nDynamics avg next-frame MSE over {num_samples} samples: {avg_loss:.4f}")
    return {
        "avg_next_frame_mse": avg_loss,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate simple Mini-Genie teacher checkpoints")
    parser.add_argument("--data_dir", type=str, default="data/moving_mnist")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    parser.add_argument("--output_dir", type=str, default="eval_output")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("SIMPLE TEACHER EVALUATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Checkpoints: {args.checkpoints_dir}")
    print(f"Output dir: {args.output_dir}")

    tokenizer, lam, dynamics = load_models(device, args.checkpoints_dir)

    frame_dataset = SingleFrameMovingMNISTDataset(
        data_dir=args.data_dir,
        split="val",
        download=False,
    )
    seq_dataset = MovingMNISTDataset(
        data_dir=args.data_dir,
        seq_len=8,
        split="val",
        download=False,
    )

    tokenizer_dir = os.path.join(args.output_dir, "tokenizer")
    dynamics_dir = os.path.join(args.output_dir, "dynamics")
    report_path = os.path.join(args.output_dir, "report.txt")
    os.makedirs(tokenizer_dir, exist_ok=True)
    os.makedirs(dynamics_dir, exist_ok=True)
    if os.path.exists(report_path):
        os.remove(report_path)

    tok_metrics = evaluate_tokenizer(tokenizer, frame_dataset, device, tokenizer_dir, args.num_samples)
    dyn_metrics = evaluate_dynamics(tokenizer, lam, dynamics, seq_dataset, device, dynamics_dir, args.num_samples)

    append_line(report_path, "Simple Teacher Evaluation")
    append_line(report_path, f"num_samples={args.num_samples}")
    append_line(report_path, f"tokenizer_avg_recon_loss={tok_metrics['avg_recon_loss']:.6f}")
    append_line(report_path, f"tokenizer_avg_unique_codes={tok_metrics['avg_unique_codes']:.2f}")
    append_line(report_path, f"dynamics_avg_next_frame_mse={dyn_metrics['avg_next_frame_mse']:.6f}")

    print("\nSaved visual comparisons in:")
    print(f"  {tokenizer_dir}")
    print(f"  {dynamics_dir}")
    print(f"  {report_path}")


if __name__ == "__main__":
    main()
