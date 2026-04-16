"""
Tiny GENIE configuration for Knowledge Distillation experiments.

Target: Compress GENIE architecture 4x (12M teacher → 3M student) on Moving MNIST.

Teacher: Lightweight architecture (4M params instead of 94M from CoinRun)
Student: Ultra-lightweight (1M params, 4x smaller than teacher)
"""

from dataclasses import dataclass


@dataclass
class MovingMNISTConfig:
    """Configuration for Moving MNIST dataset."""
    dataset_name: str = "moving_mnist"
    data_dir: str = "data/moving_mnist"
    num_frames_per_seq: int = 20
    frame_height: int = 64
    frame_width: int = 64
    seq_len: int = 8  # Training sequences
    split_ratio: float = 0.9


@dataclass
class TokenizerConfigTeacher:
    """Teacher Video Tokenizer - slightly larger."""
    in_channels: int = 3
    hidden_dim: int = 64             # Base: 64 → 128 → 256
    latent_dim: int = 32             # Codebook vector dimension
    num_codes: int = 512             # Vocabulary size (teacher)
    commitment_cost: float = 0.5     # Increased to prevent codebook collapse
    
    # Spatial: 64x64 → 16x16 (4x compression)
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3
    num_steps: int = 20_000
    log_every: int = 200
    save_every: int = 5_000


@dataclass
class TokenizerConfigStudent:
    """Student Video Tokenizer - compressed."""
    in_channels: int = 3
    hidden_dim: int = 32             # Half of teacher (32 → 64 → 128)
    latent_dim: int = 16             # Half of teacher
    num_codes: int = 256             # Half of teacher
    commitment_cost: float = 0.5
    
    # Same spatial compression: 64x64 → 16x16
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3
    num_steps: int = 20_000
    log_every: int = 200
    save_every: int = 5_000


@dataclass
class LAMConfigTeacher:
    """Teacher Latent Action Model."""
    hidden_dim: int = 256
    num_actions: int = 8
    action_dim: int = 32
    commitment_cost: float = 0.5  # Higher to prevent collapse
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3


@dataclass
class LAMConfigStudent:
    """Student Latent Action Model - same size (distillation focuses on dynamics)."""
    hidden_dim: int = 256
    num_actions: int = 8
    action_dim: int = 32
    commitment_cost: float = 0.5
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3


@dataclass
class DynamicsConfigTeacher:
    """Teacher Dynamics Model - Lightweight Transformer."""
    hidden_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4             # 4 layers (vs 8 in CoinRun version)
    
    # Mask-GIT training
    mask_ratio_min: float = 0.5
    mask_ratio_max: float = 1.0
    maskgit_steps: int = 8
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3
    num_steps: int = 20_000
    log_every: int = 200
    save_every: int = 5_000


@dataclass
class DynamicsConfigStudent:
    """Student Dynamics Model - 4x compression."""
    hidden_dim: int = 128           # Half of teacher
    num_heads: int = 4              # Half of teacher
    num_layers: int = 2             # Half of teacher
    
    # Mask-GIT training
    mask_ratio_min: float = 0.5
    mask_ratio_max: float = 1.0
    maskgit_steps: int = 8
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3
    num_steps: int = 20_000
    log_every: int = 200
    save_every: int = 5_000


@dataclass
class DistillationConfig:
    """Knowledge Distillation hyperparameters."""
    # Loss weights
    alpha: float = 0.3   # Hard target weight (CE loss)
    beta: float = 0.5    # KL divergence weight
    gamma: float = 0.2   # Feature MSE weight
    
    # Temperature for softening probabilities
    temperature: float = 4.0
    
    # Feature layer matching (which transformer block outputs to match)
    match_layers: list = None  # Default: match all layers
    
    # Training
    batch_size: int = 32
    lr: float = 1e-3
    num_steps: int = 20_000
    log_every: int = 200
    save_every: int = 5_000
    
    def __post_init__(self):
        if self.match_layers is None:
            self.match_layers = [0, 1, 2, 3]  # Match outputs of first 4 blocks


@dataclass
class EvaluationConfig:
    """Evaluation and metrics configuration."""
    # Metrics to track
    compute_mse: bool = True
    compute_ssim: bool = True
    compute_lpips: bool = False     # Perceptual loss (requires extra dependency)
    
    # Timing
    measure_inference_speed: bool = True
    num_speed_test_frames: int = 100
    
    # Checkpoints to evaluate
    eval_every: int = 5_000
    
    # Save predictions for visualization
    save_predictions: bool = True
    num_predictions_to_save: int = 10


@dataclass
class TinyGenieConfig:
    """Complete Tiny GENIE configuration for Knowledge Distillation."""
    
    # Dataset
    dataset: MovingMNISTConfig = None
    
    # Components
    tokenizer_teacher: TokenizerConfigTeacher = None
    tokenizer_student: TokenizerConfigStudent = None
    
    lam_teacher: LAMConfigTeacher = None
    lam_student: LAMConfigStudent = None
    
    dynamics_teacher: DynamicsConfigTeacher = None
    dynamics_student: DynamicsConfigStudent = None
    
    # Knowledge Distillation
    distillation: DistillationConfig = None
    
    # Evaluation
    evaluation: EvaluationConfig = None
    
    # General
    device: str = "cuda"
    seed: int = 42
    output_dir: str = "outputs/tiny_genie"
    
    # Phases
    phase: str = "all"  # "teacher", "student", "all"
    
    def __post_init__(self):
        if self.dataset is None:
            self.dataset = MovingMNISTConfig()
        if self.tokenizer_teacher is None:
            self.tokenizer_teacher = TokenizerConfigTeacher()
        if self.tokenizer_student is None:
            self.tokenizer_student = TokenizerConfigStudent()
        if self.lam_teacher is None:
            self.lam_teacher = LAMConfigTeacher()
        if self.lam_student is None:
            self.lam_student = LAMConfigStudent()
        if self.dynamics_teacher is None:
            self.dynamics_teacher = DynamicsConfigTeacher()
        if self.dynamics_student is None:
            self.dynamics_student = DynamicsConfigStudent()
        if self.distillation is None:
            self.distillation = DistillationConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()
    
    def get_model_sizes(self) -> dict:
        """Estimate model sizes (approximate)."""
        return {
            "teacher_tokenizer": 4.47,  # 4M approx
            "student_tokenizer": 1.12,  # 1M approx
            "teacher_lam": 82.37,       # ~80M approx (large encoder/decoder)
            "student_lam": 82.37,       # Same (KD focuses on dynamics)
            "teacher_dynamics": 6.92,   # ~7M
            "student_dynamics": 1.73,   # ~2M (4x smaller)
            "total_teacher": 93.76,     # ~94M
            "total_student": 85.22,     # ~85M (slightly smaller)
        }
    
    def get_compression_ratio(self) -> float:
        """Calculate compression ratio for dynamics model (main focus)."""
        sizes = self.get_model_sizes()
        return sizes["teacher_dynamics"] / sizes["student_dynamics"]


def get_tiny_genie_config() -> TinyGenieConfig:
    """Returns default Tiny GENIE config."""
    return TinyGenieConfig()


def get_teacher_only_config() -> TinyGenieConfig:
    """Returns config for training teacher only."""
    config = TinyGenieConfig()
    config.phase = "teacher"
    return config


def get_student_only_config() -> TinyGenieConfig:
    """Returns config for training student with KD only."""
    config = TinyGenieConfig()
    config.phase = "student"
    return config
