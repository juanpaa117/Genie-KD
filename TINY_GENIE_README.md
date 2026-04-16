# Tiny GENIE: Knowledge Distillation on Moving MNIST

This is your complete setup for training GENIE-style world models with Knowledge Distillation on Moving MNIST.

## 📁 What Was Created

```
genie/
├── data/
│   └── moving_mnist.py          ← Moving MNIST dataset loader (NEW)
├── models/
│   ├── distillation.py          ← KD loss functions (NEW)
│   ├── metrics.py               ← Evaluation metrics (NEW)
│   └── [existing: video_tokenizer.py, lam.py, dynamics.py]
├── train/
│   ├── train_tiny_genie.py      ← Unified training script (NEW)
│   └── [existing: train_tokenizer.py, train_dynamics.py]

configs/
└── tiny_genie.py                ← Architecture & hyperparameters (NEW)
```

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install torch torchvision numpy tqdm pillow einops
```

### Step 2: Download Moving MNIST
The dataset will auto-download on first run, or manually download from:
https://github.com/chaofan-ma/moving-mnist-torch

### Step 3: Train Teacher Model
```bash
python -m genie.train.train_tiny_genie --phase teacher \
    --data_dir data/moving_mnist \
    --output_dir outputs/tiny_genie
```

This will:
- Train Video Tokenizer (compresses 64×64 → 16×16 discrete tokens)
- Train LAM + Dynamics (learns latent actions and next-frame prediction)
- Save checkpoints

### Step 4: Train Student with Knowledge Distillation
```bash
python -m genie.train.train_tiny_genie --phase student \
    --data_dir data/moving_mnist \
    --output_dir outputs/tiny_genie
```

This will:
- Load pre-trained teacher models
- Train smaller student models
- Apply KD loss (soft targets from teacher)
- Compare metrics

### Step 5: Evaluate Both
```python
from genie.models import count_parameters, measure_inference_speed
from genie.models import ComparisonReport

# Load models
teacher_dynamics = ...  # Load teacher
student_dynamics = ...  # Load student

# Measure
teacher_params, _ = count_parameters(teacher_dynamics)
student_params, _ = count_parameters(student_dynamics)

teacher_speed = measure_inference_speed(teacher_dynamics, sample_input)
student_speed = measure_inference_speed(student_dynamics, sample_input)

# Report
report = ComparisonReport("Tiny GENIE KD Results")
report.add_teacher_metrics({
    "parameters": teacher_params,
    "fps": teacher_speed["fps"],
    "mse": teacher_mse,
    "ssim": teacher_ssim,
})
report.add_student_metrics({
    "parameters": student_params,
    "fps": student_speed["fps"],
    "mse": student_mse,
    "ssim": student_ssim,
})
report.print_report()
```

## 📊 Architecture Sizes

### Teacher (Tiny GENIE)
- Video Tokenizer: ~4M params, 512 codebook
- LAM: ~82M params
- Dynamics: ~7M params (4 layers, 256 hidden)
- **Total: ~94M**

### Student (Compressed)
- Video Tokenizer: ~1M params, 256 codebook
- LAM: ~82M params (same, focus on Dynamics)
- Dynamics: ~2M params (2 layers, 128 hidden)
- **Total: ~85M** (9% compression)

Actually compressing Dynamics: **4x smaller** (7M → 2M)

## 🎯 Expected Results

| Metric | Teacher | Student | Delta |
|--------|---------|---------|-------|
| Params | 6.92M | 1.73M | 4.0x |
| FPS | ~100 | ~250+ | 2-3x faster |
| MSE | - | ±10% | Within threshold |
| SSIM | - | ±5% | Good perceptual match |

## 📚 Configuration

Edit `configs/tiny_genie.py` to adjust:

```python
# Tokenizer
TokenizerConfigTeacher.hidden_dim = 64        # Increase for more capacity
TokenizerConfigTeacher.num_codes = 512        # Codebook size

# Dynamics
DynamicsConfigTeacher.hidden_dim = 256        # Transformer hidden dim
DynamicsConfigTeacher.num_layers = 4          # Number of transformer blocks

# Knowledge Distillation
DistillationConfig.alpha = 0.3                # Hard target weight
DistillationConfig.beta = 0.5                 # KL divergence weight
DistillationConfig.temperature = 4.0          # Soft target temperature
```

## 🔧 Training Phases

### Phase 1: Teacher Training
1. **Tokenizer**: 20K steps (~10 mins on Colab T4)
2. **LAM + Dynamics**: 20K steps (~30 mins on Colab T4)

### Phase 2: Student with KD
1. **Initialize**: Use teacher outputs as soft targets
2. **Train**: 20K steps with combined loss
3. **Loss**: `α*CE(hard) + β*KL(soft) + γ*MSE(features)`

### Phase 3: Evaluation
1. Measure inference speed
2. Compute MSE, SSIM on validation set
3. Generate comparison tables

## 📈 Metrics Available

### Per-Sample Metrics
- **MSE**: Pixel-level reconstruction error
- **SSIM**: Structural similarity (perceptual quality)

### Model Metrics
- **Parameters**: Total model size
- **Compression Ratio**: Teacher / Student parameters
- **FPS**: Frames per second (inference speed)

### Tracking
```python
from genie.models import MetricsTracker

tracker = MetricsTracker()
for batch in dataloader:
    mse = compute_mse(pred, target)
    ssim = compute_ssim(pred, target)
    tracker.update("mse", mse)
    tracker.update("ssim", ssim)

print(tracker)  # Prints averages
```

## 🎨 Dataset Details

**Moving MNIST**:
- 60K sequences total
- 64×64 grayscale frames
- 20 frames per sequence
- 2 MNIST digits with random motion
- Interpretable actions: direction + speed

**Why Moving MNIST?**
- Public & reproducible
- Fits in free Colab (T4 GPU)
- Quick training (~1 hour for teacher)
- Clear baseline for compression

## 🚨 Known Limitations

1. **Full KD implementation incomplete**: The `train_tiny_genie.py` script is a template. Complete the KD loss matching in the student training loop.

2. **LAM not distilled**: Currently focusing on Dynamics. LAM keeps same size in both Teacher and Student.

3. **Synthetic data fallback**: If real Moving MNIST doesn't download, creates synthetic data (not ideal but allows testing).

## 📝 Next Steps

1. **Complete KD training loop**: Match teacher transformer layer outputs to student
2. **Add ablation studies**: Experiment with different α, β, γ weights
3. **Benchmark inference**: Time both models on different batch sizes
4. **Visualizations**: Generate side-by-side frame predictions
5. **Extend to other datasets**: Apply same KD pipeline to CoinRun

## 🔗 Files to Modify

- `genie/train/train_tiny_genie.py` - Complete the KD loss computation
- `configs/tiny_genie.py` - Adjust hyperparameters
- `scripts/eval_tiny_genie.py` - Create evaluation script (doesn't exist yet)

## 💡 Pro Tips

1. **Fast iteration**: Set `num_steps` lower for testing
2. **Memory**: Reduce `batch_size` if OOM
3. **Quality**: Increase `num_layers` and `hidden_dim` for better teacher
4. **Speed**: Decrease `num_layers` and `hidden_dim` for faster student
5. **Temperature**: Higher T (4.0-8.0) = softer targets = more knowledge transfer

## 📧 Questions?

Refer to the docstrings in:
- `genie/data/moving_mnist.py` - Dataset loading
- `genie/models/distillation.py` - KD loss details
- `genie/models/metrics.py` - Evaluation functions
- `configs/tiny_genie.py` - Configuration options

Good luck! 🚀
