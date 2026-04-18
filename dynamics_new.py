import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from genie.data import MovingMNISTDataset
from genie.models import VideoTokenizer, LatentActionModel, DynamicsModel
from configs.tiny_genie import get_tiny_genie_config

device = "cuda" if torch.cuda.is_available() else "cpu"
config = get_tiny_genie_config()

# 1. CARGAR Y CONGELAR TOKENIZER Y LAM
# Reemplaza la línea 12 con esto:
tokenizer = VideoTokenizer(
    in_channels=config.tokenizer_teacher.in_channels,
    hidden_dim=config.tokenizer_teacher.hidden_dim,
    latent_dim=config.tokenizer_teacher.latent_dim,
    num_codes=config.tokenizer_teacher.num_codes
).to(device)

# Haz lo mismo para el LAM si lo tienes igual:
lam = LatentActionModel(
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.lam_teacher.hidden_dim,
    commitment_cost=config.lam_teacher.commitment_cost
).to(device)
lam.load_state_dict(torch.load("checkpoints/lam_solo.pt")["model_state_dict"])



for model in [tokenizer, lam]:
    model.eval()
    for p in model.parameters(): p.requires_grad = False

# 2. CREAR DYNAMICS
dynamics = DynamicsModel(
    num_tokens=config.tokenizer_teacher.num_codes,
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.dynamics_teacher.hidden_dim,
    num_heads=config.dynamics_teacher.num_heads,
    num_layers=config.dynamics_teacher.num_layers,
).to(device)

optimizer = torch.optim.AdamW(dynamics.parameters(), lr=config.dynamics_teacher.lr)
dataset = MovingMNISTDataset(data_dir="data/moving_mnist", seq_len=8, split="train")
loader = DataLoader(dataset, batch_size=16, shuffle=True)

print("🚀 Entrenando Dynamics con LAM congelado...")

for step in range(200):
    frames = next(iter(loader)).to(device)
    B, S = frames.shape[0], frames.shape[1]
    
    with torch.no_grad():
        # Obtener tokens y acciones reales del LAM
        f_t_tokens = tokenizer.encode(frames[:, :-1].reshape(-1, 3, 64, 64)).reshape(B, S-1, -1)
        f_t1_tokens = tokenizer.encode(frames[:, 1:].reshape(-1, 3, 64, 64)).reshape(B, S-1, -1)
        
        _, indices, _, _ = lam(frames[:, :-1].reshape(-1, 3, 64, 64), 
                       frames[:, 1:].reshape(-1, 3, 64, 64))
        action_emb = lam.get_action_embedding(indices)

    # Entrenar Dynamics para predecir f_t1_tokens
    # IMPORTANTE: Mask Ratio alto (0.75) para que aprenda a usar la acción
    loss = dynamics(f_t_tokens.reshape(-1, 256), action_emb, f_t1_tokens.reshape(-1, 256), mask_ratio=0.75)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if step % 100 == 0:
        print(f"Step {step}: Dynamics Loss={loss:.4f}")

torch.save({"model_state_dict": dynamics.state_dict()}, "checkpoints/dynamics_solo.pt")
print("✅ Dynamics guardado.")