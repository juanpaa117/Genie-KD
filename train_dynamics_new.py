import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from genie.data import MovingMNISTDataset
from genie.models import VideoTokenizer, LatentActionModel, DynamicsModel
from configs.tiny_genie import get_tiny_genie_config
from tqdm import tqdm
device = "cuda" if torch.cuda.is_available() else "cpu"
config = get_tiny_genie_config()

# 1. CARGAR DATASET
dataset = MovingMNISTDataset(data_dir=config.dataset.data_dir, seq_len=config.dataset.seq_len, split="train")
loader = DataLoader(dataset, batch_size=config.dynamics_teacher.batch_size, shuffle=True)

# Helper para iterar infinitamente por pasos en lugar de épocas
def cycle(dl):
    while True:
        for data in dl:
            yield data
train_iter = iter(cycle(loader))

# 2. CARGAR Y CONGELAR TOKENIZER (Ya debe estar entrenado)
tokenizer = VideoTokenizer(
    in_channels=config.tokenizer_teacher.in_channels,
    hidden_dim=config.tokenizer_teacher.hidden_dim,
    latent_dim=config.tokenizer_teacher.latent_dim,
    num_codes=config.tokenizer_teacher.num_codes
).to(device)
# Asumiendo que ya tienes un checkpoint del tokenizer:
# tokenizer.load_state_dict(torch.load("checkpoints/tokenizer.pt")["model_state_dict"])
tokenizer.eval()
for p in tokenizer.parameters(): 
    p.requires_grad = False

# 3. INICIALIZAR LAM Y DYNAMICS (El Teacher)
lam = LatentActionModel(
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.lam_teacher.hidden_dim,
    commitment_cost=config.lam_teacher.commitment_cost
).to(device)

dynamics = DynamicsModel(
    num_tokens=config.tokenizer_teacher.num_codes,
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.dynamics_teacher.hidden_dim,
    num_heads=config.dynamics_teacher.num_heads,
    num_layers=config.dynamics_teacher.num_layers,
).to(device)

# 4. OPTIMIZADOR CONJUNTO
# Unimos los parámetros de ambos modelos para que aprendan a la par
optimizer = torch.optim.AdamW([
    {'params': lam.parameters(), 'lr': config.lam_teacher.lr},
    {'params': dynamics.parameters(), 'lr': config.dynamics_teacher.lr}
])

print(f"🚀 Iniciando entrenamiento conjunto (LAM + Dynamics) por {config.dynamics_teacher.num_steps} pasos...")

# AHORA SÍ USA LA CONFIGURACIÓN: 20,000 pasos
pbar = tqdm(range(config.dynamics_teacher.num_steps), desc="Training Teacher", unit="step")
    
for step in pbar:
    lam.train()
    dynamics.train()
    
    frames = next(train_iter).to(device)
    B, S = frames.shape[0], frames.shape[1]
    
    # Preparar frames t y t+1
    f_t = frames[:, :-1].reshape(-1, 3, 64, 64)
    f_t1 = frames[:, 1:].reshape(-1, 3, 64, 64)
    
    # ==========================================
    # FORWARD LAM
    # ==========================================
    recon, indices, vq_loss, lam_entropy = lam(f_t, f_t1)
    
    # Cálculo de LAM Loss usando MAE
    recon_loss = F.l1_loss(recon, f_t1) 
    
    # Diversity Loss (Asegurar que use las 8 acciones)
    counts = torch.bincount(indices, minlength=config.lam_teacher.num_actions).float()
    probs = counts / (counts.sum() + 1e-8)
    diversity_entropy = -torch.sum(probs * torch.log(probs + 1e-8))
    
    # LAM Total Loss
    lam_total_loss = recon_loss + vq_loss - (0.1 * lam_entropy) - (1.0 * diversity_entropy)
    action_emb = lam.get_action_embedding(indices)

    # ==========================================
    # FORWARD DYNAMICS
    # ==========================================
    with torch.no_grad():
        # Extraer tokens reales con el Tokenizer congelado
        f_t_tokens = tokenizer.encode(f_t).reshape(B, S-1, -1)
        f_t1_tokens = tokenizer.encode(f_t1).reshape(B, S-1, -1)
    
    # Dynamics predice f_t1_tokens condicionado por la acción del LAM
    dyn_loss = dynamics(
        f_t_tokens.reshape(-1, f_t_tokens.shape[-1]), 
        action_emb, 
        f_t1_tokens.reshape(-1, f_t1_tokens.shape[-1]), 
        mask_ratio=0.75
    )
    
    # ==========================================
    # BACKPROPAGATION CONJUNTO
    # ==========================================
    # Sumamos ambas pérdidas. LAM aprende a representar la acción, 
    # y Dynamics aprende a usarla para predecir.
    total_loss = lam_total_loss + dyn_loss
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    # LOGS
    if step % 10 == 0:
        unique_actions = len(torch.unique(indices))
        # Esto actualiza los numeritos a la derecha de la barra
        pbar.set_postfix({
            "DynLoss": f"{dyn_loss:.3f}",
            "MAE": f"{recon_loss:.3f}",
            "Acts": f"{unique_actions}/8"
        })
              
    # GUARDAR CHECKPOINTS
    if step > 0 and step % config.dynamics_teacher.save_every == 0:
        torch.save({"model_state_dict": lam.state_dict()}, "checkpoints/lam_teacher.pt")
        torch.save({"model_state_dict": dynamics.state_dict()}, "checkpoints/dynamics_teacher.pt")
        print(f"💾 Checkpoints guardados en el paso {step}")

# Guardado final
torch.save({"model_state_dict": lam.state_dict()}, "checkpoints/lam_teacher_final.pt")
torch.save({"model_state_dict": dynamics.state_dict()}, "checkpoints/dynamics_teacher_final.pt")
print("✅ Entrenamiento conjunto finalizado.")