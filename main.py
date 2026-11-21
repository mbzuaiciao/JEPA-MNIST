import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# ----------------------------
# Data
# ----------------------------
transform = transforms.ToTensor()
train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(train_set, batch_size=128, shuffle=True, drop_last=True)

# ----------------------------
# Helpers: split image into 4 quadrants
# ----------------------------
def split_quadrants(x):
    # x: [B, 1, 28, 28]
    q1 = x[:, :, :14, :14]
    q2 = x[:, :, :14, 14:]
    q3 = x[:, :, 14:, :14]
    q4 = x[:, :, 14:, 14:]
    return [q1, q2, q3, q4]

def sample_context_target(x):
    quads = split_quadrants(x)
    B = x.size(0)
    target_idx = torch.randint(0, 4, (B,), device=x.device)

    context = []
    target = []
    for b in range(B):
        t = target_idx[b].item()
        ctx = [quads[i][b] for i in range(4) if i != t]   # 3 quadrants
        context.append(torch.cat(ctx, dim=0))             # [3, 14, 14]
        target.append(quads[t][b])                        # [1, 14, 14]

    context = torch.stack(context)  # [B, 3, 14, 14]
    target = torch.stack(target)    # [B, 1, 14, 14]
    return context, target

# ----------------------------
# Simple encoder and predictor
# ----------------------------
class Encoder(nn.Module):
    def __init__(self, in_ch, dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                    # 14 -> 7
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                    # 7 -> 3
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, dim)
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1)

class Predictor(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, z):
        return F.normalize(self.net(z), dim=-1)

online_encoder = Encoder(in_ch=3).to(device)   # context = 3 channels
target_encoder = Encoder(in_ch=1).to(device)   # target = 1 channel
predictor = Predictor().to(device)

# initialize target encoder from online encoder "shape-compatible" layers manually
# (only because input channels differ)
for p in target_encoder.parameters():
    p.requires_grad = False

opt = torch.optim.Adam(list(online_encoder.parameters()) + list(predictor.parameters()), lr=1e-3)

# ----------------------------
# EMA update for target encoder
# ----------------------------
@torch.no_grad()
def ema_update(target, online, m=0.99):
    t_state = target.state_dict()
    o_state = online.state_dict()
    for k in t_state.keys():
        if k in o_state and t_state[k].shape == o_state[k].shape:
            t_state[k].mul_(m).add_(o_state[k], alpha=1 - m)
    target.load_state_dict(t_state)

# warm start target encoder for matching layers
ema_update(target_encoder, online_encoder, m=0.0)

# ----------------------------
# Training
# ----------------------------
for epoch in range(100):
    total_loss = 0.0
    for x, _ in loader:
        x = x.to(device)

        context, target = sample_context_target(x)

        z_context = online_encoder(context)              # predict from visible quadrants
        pred = predictor(z_context)

        with torch.no_grad():
            z_target = target_encoder(target)            # embedding of missing quadrant

        loss = F.mse_loss(pred, z_target)

        opt.zero_grad()
        loss.backward()
        opt.step()
        ema_update(target_encoder, online_encoder, m=0.99)

        total_loss += loss.item()

    print(f"Epoch {epoch+1}: loss = {total_loss / len(loader):.4f}")

# ----------------------------
# Visualization
# ----------------------------
import matplotlib.pyplot as plt
import umap
import numpy as np

print("Extracting embeddings for UMAP visualization...")
test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=2000, shuffle=False)

online_encoder.eval()
embeddings = []
labels_list = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        # Use a fixed context (first 3 quadrants) for evaluation
        quads = split_quadrants(x)
        # quads[i] is [B, 1, 14, 14]. Concat along channel dim=1 to get [B, 3, 14, 14]
        ctx = torch.cat([quads[0], quads[1], quads[2]], dim=1) 
        
        z = online_encoder(ctx)
        embeddings.append(z.cpu())
        labels_list.append(y)
        break  # Evaluate on just the first 2000 images for speed

embeddings = torch.cat(embeddings, dim=0).numpy()
labels_array = torch.cat(labels_list, dim=0).numpy()

print(f"Running UMAP on {len(embeddings)} images...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
embedding_2d = reducer.fit_transform(embeddings)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=labels_array, cmap='tab10', s=10)
plt.colorbar(scatter, label='Digit Class')
plt.title('UMAP visualization of JEPA-MNIST Embeddings')
plt.savefig('umap_visualization.png')
print("Saved visualization to umap_visualization.png! Open it to see the clusters.")