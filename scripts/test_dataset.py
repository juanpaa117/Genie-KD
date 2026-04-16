#!/usr/bin/env python
"""
Quick test script to validate Moving MNIST dataset.

This script:
1. Attempts to load/download Moving MNIST
2. Checks dataset sizes and shapes
3. Displays sample batches
4. Confirms everything is ready for training
"""

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from genie.data import (
    MovingMNISTDataset,
    SingleFrameMovingMNISTDataset,
    get_moving_mnist_loaders,
)


def test_single_frame_dataset():
    """Test single frame dataset (for tokenizer training)."""
    print("\n" + "="*70)
    print("TEST 1: Single Frame Dataset (for Tokenizer)")
    print("="*70)
    
    try:
        print("Loading Single Frame Moving MNIST dataset...")
        dataset = SingleFrameMovingMNISTDataset(
            data_dir="data/moving_mnist",
            split="train",
            download=True,
        )
        
        print(f"✅ Dataset loaded successfully")
        print(f"   Total frames: {len(dataset)}")
        
        # Get a sample
        sample = dataset[0]
        print(f"   Sample shape: {sample.shape}")
        print(f"   Sample dtype: {sample.dtype}")
        print(f"   Sample range: [{sample.min():.4f}, {sample.max():.4f}]")
        
        # Try a batch
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        batch = next(iter(loader))
        print(f"   Batch shape: {batch.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_sequence_dataset():
    """Test sequence dataset (for LAM/Dynamics training)."""
    print("\n" + "="*70)
    print("TEST 2: Sequence Dataset (for LAM + Dynamics)")
    print("="*70)
    
    try:
        print("Loading Sequence Moving MNIST dataset...")
        dataset = MovingMNISTDataset(
            data_dir="data/moving_mnist",
            seq_len=8,
            split="train",
            download=True,
        )
        
        print(f"✅ Dataset loaded successfully")
        print(f"   Total sequences: {len(dataset)}")
        print(f"   Sequence length: 8 frames")
        
        # Get a sample
        sample = dataset[0]
        print(f"   Sample shape: {sample.shape}")
        print(f"   Sample dtype: {sample.dtype}")
        print(f"   Sample range: [{sample.min():.4f}, {sample.max():.4f}]")
        
        # Try a batch
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        batch = next(iter(loader))
        print(f"   Batch shape: {batch.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_convenience_loaders():
    """Test convenience loaders."""
    print("\n" + "="*70)
    print("TEST 3: Convenience DataLoaders")
    print("="*70)
    
    try:
        print("Getting convenience loaders...")
        train_loader, val_loader = get_moving_mnist_loaders(
            data_dir="data/moving_mnist",
            seq_len=8,
            batch_size=4,
            num_workers=0,  # Set to 0 for testing
            split_type="sequences",
        )
        
        print(f"✅ Loaders created successfully")
        
        # Sample from train
        train_batch = next(iter(train_loader))
        print(f"   Train batch shape: {train_batch.shape}")
        
        # Sample from val
        val_batch = next(iter(val_loader))
        print(f"   Val batch shape: {val_batch.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_data_statistics():
    """Check data statistics."""
    print("\n" + "="*70)
    print("TEST 4: Data Statistics")
    print("="*70)
    
    try:
        print("Computing statistics on 100 samples...")
        dataset = SingleFrameMovingMNISTDataset(
            data_dir="data/moving_mnist",
            split="train",
            download=False,  # Use already loaded data
        )
        
        loader = DataLoader(dataset, batch_size=25, num_workers=0)
        
        all_frames = []
        for batch in loader:
            all_frames.append(batch.numpy())
            if len(all_frames) >= 4:  # 100 samples
                break
        
        all_frames = np.concatenate(all_frames, axis=0)[:100]
        
        print(f"   Total samples: {all_frames.shape[0]}")
        print(f"   Mean: {all_frames.mean():.4f}")
        print(f"   Std: {all_frames.std():.4f}")
        print(f"   Min: {all_frames.min():.4f}")
        print(f"   Max: {all_frames.max():.4f}")
        print(f"   Range: [{all_frames.min():.4f}, {all_frames.max():.4f}]")
        
        # Check if normalized [0, 1]
        if all_frames.min() >= 0 and all_frames.max() <= 1:
            print("   ✅ Data properly normalized to [0, 1]")
        else:
            print("   ⚠️  Data not in [0, 1] range")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "█"*70)
    print("█  MOVING MNIST DATASET VALIDATION")
    print("█"*70)
    
    results = []
    
    # Test 1: Single frame
    results.append(("Single Frame Dataset", test_single_frame_dataset()))
    
    # Test 2: Sequences
    results.append(("Sequence Dataset", test_sequence_dataset()))
    
    # Test 3: Loaders
    results.append(("Convenience Loaders", test_convenience_loaders()))
    
    # Test 4: Statistics
    results.append(("Data Statistics", test_data_statistics()))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} | {name}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n" + "🎉 "*20)
        print("All tests passed! Dataset is ready for training.")
        print("🎉 "*20)
        return 0
    else:
        print("\n⚠️  Some tests failed. Check error messages above.")
        return 1


if __name__ == "__main__":
    exit(main())
