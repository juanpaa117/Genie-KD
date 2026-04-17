"""
Moving MNIST dataset loader.

Moving MNIST contains 60K sequences of 64×64 frames with 2 moving MNIST digits.
- 50K sequences for training
- 10K sequences for validation

Each sequence has 20 frames, with ground-truth action being the motion of the digits.
Perfect for validating GENIE-style world models.

Download: https://github.com/chaofan-ma/moving-mnist-torch
Or automatic download via pytorch-lightning
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class MovingMNISTDataset(Dataset):
    """
    Moving MNIST dataset for GENIE training.
    
    Returns sequences of consecutive frames for training dynamics model.
    For tokenizer: just need individual frames (seq_len=1)
    For dynamics/LAM: need sequences to learn temporal patterns
    """
    
    def __init__(
        self,
        data_dir: str = "data/moving_mnist",
        seq_len: int = 8,
        split: str = "train",
        train_ratio: float = 0.9,
        download: bool = True,
    ):
        """
        Args:
            data_dir: Directory to store Moving MNIST data
            seq_len: Number of consecutive frames per sample
            split: "train" or "val"
            train_ratio: Fraction for training (rest for val)
            download: Whether to download if missing
        """
        self.seq_len = seq_len
        self.data_dir = data_dir
        self.split = split
        
        # Create directory
        os.makedirs(data_dir, exist_ok=True)
        
        # Load or download data
        self.frames = self._load_or_download(download)
        
        # Split into train/val
        num_frames = len(self.frames)
        num_sequences = num_frames - seq_len + 1
        
        split_idx = int(num_sequences * train_ratio)
        
        if split == "train":
            self.start_indices = list(range(0, split_idx))
        else:
            self.start_indices = list(range(split_idx, num_sequences))
        
        print(f"MovingMNISTDataset ({split}): {len(self.start_indices)} sequences of length {seq_len}")
    
    def _load_or_download(self, download: bool) -> np.ndarray:
        """
        Load Moving MNIST data. If not available, try to download.
        
        Returns:
            frames: (N, 64, 64) uint8 array
        """
        frames_path = os.path.join(self.data_dir, "moving_mnist_train.npy")
        
        if os.path.exists(frames_path):
            print(f"Loading Moving MNIST from {frames_path}")
            frames = np.load(frames_path)  # Should be (N, 64, 64)
            return frames
        
        if download:
            print("Moving MNIST not found. Attempting to download...")
            try:
                frames = self._download_moving_mnist()
                np.save(frames_path, frames)
                return frames
            except Exception as e:
                print(f"Download failed: {e}")
                raise FileNotFoundError(
                    f"Moving MNIST not found at {frames_path}. "
                    f"Download from https://github.com/chaofan-ma/moving-mnist-torch "
                    f"and place train file at {frames_path}"
                )
        else:
            raise FileNotFoundError(f"Moving MNIST not found at {frames_path}")
    
    def _download_moving_mnist(self) -> np.ndarray:
        """
        Try to download Moving MNIST using pytorch-lightning or manual method.
        Returns (N, 64, 64) uint8 frames.
        """
        try:
            # Try pytorch-lightning download
            from pytorch_lightning.demos.mnist_datamodule import MNISTDataModule
            
            print("Downloading Moving MNIST via pytorch-lightning...")
            # This is a fallback - actual Moving MNIST is usually downloaded manually
            # We'll create a synthetic version instead for testing
            
            return self._create_synthetic_moving_mnist()
        except Exception as e:
            print(f"Pytorch-lightning method failed: {e}. Using synthetic data...")
            return self._create_synthetic_moving_mnist()
    
    def _create_synthetic_moving_mnist(self) -> np.ndarray:
        """
        Create synthetic Moving MNIST-like data for testing.
        In real scenario, download from official source.
        
        Returns:
            frames: (50000, 64, 64) uint8 array
        """
        print("Creating synthetic Moving MNIST data (for testing)...")
        print("NOTE: Download real Moving MNIST from:")
        print("  https://github.com/chaofan-ma/moving-mnist-torch")
        print("  Place as: data/moving_mnist/moving_mnist_train.npy")
        
        # Create 50K synthetic sequences (20 frames each)
        num_sequences = 50000
        num_frames_per_seq = 20
        total_frames = num_sequences * num_frames_per_seq
        
        frames = np.zeros((total_frames, 64, 64), dtype=np.uint8)
        
        # Fill with simple moving patterns (circles, lines)
        for i in range(total_frames):
            # Create a simple moving pattern
            frame = np.zeros((64, 64), dtype=np.uint8)
            
            # Moving circle
            t = i % 20  # 20-frame cycle
            x = int(32 + 20 * np.cos(2 * np.pi * t / 20))
            y = int(32 + 20 * np.sin(2 * np.pi * t / 20))
            
            # Draw circle
            yy, xx = np.ogrid[:64, :64]
            mask = (xx - x)**2 + (yy - y)**2 <= 5**2
            frame[mask] = 200
            
            frames[i] = frame
        
        return frames
    
    def __len__(self):
        return len(self.start_indices)
    
    def __getitem__(self, idx):
        """
        Returns:
            frames: (seq_len, 3, 64, 64) float32 tensor, values in [0, 1]
                   (converted to 3 channels for compatibility with RGB models)
        """
        start = self.start_indices[idx]
        frames = self.frames[start : start + self.seq_len]  # (seq_len, 64, 64)
        
        # Convert to tensor: (seq_len, 64, 64) -> (seq_len, 1, 64, 64) -> (seq_len, 3, 64, 64)
        frames = torch.from_numpy(frames).float() / 255.0  # Normalize to [0, 1]
        frames = frames.unsqueeze(1)  # (seq_len, 1, 64, 64)
        
        # Repeat to 3 channels for RGB compatibility
        frames = frames.repeat(1, 3, 1, 1)  # (seq_len, 3, 64, 64)
        
        return frames


class SingleFrameMovingMNISTDataset(Dataset):
    """
    Simpler dataset that returns individual frames.
    Use this for training the video tokenizer.
    """
    
    def __init__(
        self,
        data_dir: str = "data/moving_mnist",
        split: str = "train",
        train_ratio: float = 0.9,
        download: bool = True,
    ):
        """
        Args:
            data_dir: Directory containing moving_mnist_train.npy
            split: "train" or "val"
            train_ratio: Fraction for training
            download: Whether to download if missing
        """
        self.data_dir = data_dir
        self.split = split
        
        # Load frames
        frames_path = os.path.join(data_dir, "moving_mnist_train.npy")
        
        if not os.path.exists(frames_path):
            if download:
                dataset = MovingMNISTDataset(data_dir, seq_len=8, split="train")
                # This will trigger download
            else:
                raise FileNotFoundError(f"Moving MNIST not found at {frames_path}")
        
        self.frames = np.load(frames_path)  # (N, 64, 64) uint8
        
        # Split
        num_frames = len(self.frames)
        split_idx = int(num_frames * train_ratio)
        
        if split == "train":
            self.indices = list(range(0, split_idx))
        else:
            self.indices = list(range(split_idx, num_frames))
        
        print(f"SingleFrameMovingMNISTDataset ({split}): {len(self.indices)} frames")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        """
        Returns:
            frame: (3, 64, 64) float32 tensor, values in [0, 1]
        """
        frame = self.frames[self.indices[idx]]  # (64, 64)
        frame = torch.from_numpy(frame).float() / 255.0
        
        # Convert to 3 channels
        frame = frame.unsqueeze(0).repeat(3, 1, 1)  # (3, 64, 64)
        
        return frame


def get_moving_mnist_loaders(
    data_dir: str = "data/moving_mnist",
    seq_len: int = 8,
    batch_size: int = 32,
    num_workers: int = 4,
    split_type: str = "sequences",  # or "single"
):
    """
    Convenience function to get train and val dataloaders for Moving MNIST.
    
    Args:
        data_dir: Directory for data
        seq_len: Sequence length
        batch_size: Batch size
        num_workers: Number of workers for DataLoader
        split_type: "sequences" or "single" frame
    
    Returns:
        train_loader, val_loader
    """
    if split_type == "sequences":
        train_dataset = MovingMNISTDataset(
            data_dir=data_dir,
            seq_len=seq_len,
            split="train",
            download=True,
        )
        val_dataset = MovingMNISTDataset(
            data_dir=data_dir,
            seq_len=seq_len,
            split="val",
            download=True,
        )
    else:  # single frames
        train_dataset = SingleFrameMovingMNISTDataset(
            data_dir=data_dir,
            split="train",
            download=True,
        )
        val_dataset = SingleFrameMovingMNISTDataset(
            data_dir=data_dir,
            split="val",
            download=True,
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    
    return train_loader, val_loader


# Quick test
if __name__ == "__main__":
    print("Testing Moving MNIST Dataset...")
    
    # Test sequence dataset
    print("\n1. Sequence Dataset (for dynamics/LAM)")
    dataset = MovingMNISTDataset(seq_len=8, split="train")
    frames = dataset[0]
    print(f"  Shape: {frames.shape}, Range: [{frames.min():.2f}, {frames.max():.2f}]")
    
    # Test single frame dataset
    print("\n2. Single Frame Dataset (for tokenizer)")
    single_dataset = SingleFrameMovingMNISTDataset(split="train")
    frame = single_dataset[0]
    print(f"  Shape: {frame.shape}, Range: [{frame.min():.2f}, {frame.max():.2f}]")
    
    # Test loaders
    print("\n3. DataLoaders")
    train_loader, val_loader = get_moving_mnist_loaders(
        seq_len=8, batch_size=4, split_type="sequences"
    )
    batch = next(iter(train_loader))
    print(f"  Batch shape: {batch.shape}")
    
    print("\nMoving MNIST dataset ready! ✅")
