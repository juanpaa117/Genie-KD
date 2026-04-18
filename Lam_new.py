import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from genie.data import MovingMNISTDataset
from genie.models import LatentActionModel, count_parameters
from configs.tiny_genie import get_tiny_genie_config

device = "cuda" if torch.cuda.is_available() else "cpu"
config = get_tiny_genie_config()

# Cargar Dataset
dataset = MovingMNISTDataset(data_dir="data/moving_mnist", seq_len=8, split="train")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Crear LAM (Asegúrate de haber bajado el hidden_dim en config)
lam = LatentActionModel(
    num_actions=config.lam_teacher.num_actions,
    action_dim=config.lam_teacher.action_dim,
    hidden_dim=config.lam_teacher.hidden_dim,
    commitment_cost=config.lam_teacher.commitment_cost,
).to(device)

optimizer = torch.optim.AdamW(lam.parameters(), lr=5e-4)

print(f"🚀 Entrenando LAM solo... Parámetros: {count_parameters(lam)[1]}")

for step in range(100):  # 2000 pasos suelen bastar para Moving MNIST
    frames = next(iter(loader)).to(device)
    
    # Tomamos pares de frames (t y t+1)
    f_t = frames[:, :-1].reshape(-1, 3, 64, 64)
    f_t1 = frames[:, 1:].reshape(-1, 3, 64, 64)
    
        # Busca esta línea en tu archivo de entrenamiento y cámbiala:
    recon, indices, vq_loss, entropy = lam(f_t, f_t1)

    # Calcula la pérdida sumando la entropía (con signo negativo para maximizarla)
    loss = F.mse_loss(recon, f_t1) + vq_loss - (0.1 * entropy)
    
    
    # --- Diversity Loss (Para evitar Acción Única) ---
    # Calculamos la distribución de acciones en el batch
    counts = torch.bincount(indices, minlength=config.lam_teacher.num_actions).float()
    probs = counts / (counts.sum() + 1e-8)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8))
    
    total_loss = loss + vq_loss - (1.0 * entropy)
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    if step % 50 == 0:
        unique = len(torch.unique(indices))
        print(f"Step {step}: Loss={loss:.4f}, Acciones Usadas={unique}")

torch.save({"model_state_dict": lam.state_dict()}, "checkpoints/lam_solo.pt")
print("✅ LAM guardado en checkpoints/lam_solo.pt")