import numpy as np
from scipy.sparse import lil_matrix, csr_matrix

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class SimCLREncoder(nn.Module):
        """
        1D CNN encoder for calcium signal contrastive representation learning.

        Architecture:
          Conv1d(1→32, k=7, pad=3) → BN → ReLU → MaxPool1d(2)
          Conv1d(32→64, k=5, pad=2) → BN → ReLU → MaxPool1d(2)
          Conv1d(64→128, k=3, pad=1) → BN → ReLU → AdaptiveAvgPool1d(1)
          → h ∈ ℝ¹²⁸  (representation used at inference)
          Projection head (training only):
            Linear(128→128) → ReLU → Linear(128→64) → L2-normalise
        """
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
            )
            self.proj_head = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 64),
            )

        def forward(self, x, project=False):
            # x: (B, T) → unsqueeze channel → (B, 1, T)
            if x.ndim == 2:
                x = x.unsqueeze(1)
            h = self.encoder(x).squeeze(-1)   # (B, 128)
            if project:
                z = self.proj_head(h)
                z = F.normalize(z, dim=1)
                return z
            return h
else:
    SimCLREncoder = None


def calcium_augment(signals_batch, T):
    """
    Apply one random augmentation per sample in a batch of calcium signals.

    Augmentation pool:
      0. Circular phase shift    — ±50 % of T (simulates recording start offset)
      1. Amplitude scale         — ×U(0.6, 1.4) (intensity calibration variation)
      2. Gaussian noise          — σ = 5 % of signal range (detector noise)
      3. Slow sinusoidal drift   — ±10 % amplitude, random phase (photobleach residual)

    Parameters
    ----------
    signals_batch : (B, T) float32 numpy array — z-scored active pixel signals
    T             : int — signal length

    Returns
    -------
    augmented : (B, T) float32 numpy array
    """
    B = signals_batch.shape[0]
    out = signals_batch.copy()

    for i in range(B):
        sig = out[i].copy()
        aug_type = np.random.randint(0, 4)

        if aug_type == 0:
            shift = np.random.randint(-T // 2, T // 2 + 1)
            sig = np.roll(sig, shift)
        elif aug_type == 1:
            sig = sig * np.random.uniform(0.6, 1.4)
        elif aug_type == 2:
            sig_range = max(float(np.ptp(sig)), 1e-6)
            sig = sig + np.random.randn(T).astype(np.float32) * 0.05 * sig_range
        else:
            sig_range = max(float(np.ptp(sig)), 1e-6)
            t_arr = np.linspace(0.0, 2.0 * np.pi, T, dtype=np.float32)
            phase = np.random.uniform(0.0, 2.0 * np.pi)
            drift = (0.1 * sig_range * np.sin(t_arr + phase)).astype(np.float32)
            sig = sig + drift

        out[i] = sig

    return out


def _nt_xent_loss(z_i, z_j, temperature=0.5):
    """
    NT-Xent contrastive loss over a batch of paired embedding vectors.

    For a batch of B pairs: 2B embeddings total; the positive pair for sample i
    is i+B (and vice versa). All other 2B-2 entries are negatives.

    Parameters
    ----------
    z_i, z_j    : (B, D) L2-normalised torch tensors — two augmented views
    temperature : float — sharpens the softmax; lower → harder negatives

    Returns
    -------
    loss : scalar torch tensor
    """
    import torch
    import torch.nn.functional as F

    B = z_i.shape[0]
    z = torch.cat([z_i, z_j], dim=0)                         # (2B, D)
    sim = torch.mm(z, z.T) / temperature                      # (2B, 2B)

    # Mask diagonal (self-similarity → -inf so it never wins)
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, float('-inf'))

    # Positive pair index: for row i, the positive is at i+B (or i-B for second half)
    labels = torch.arange(B, device=z.device)
    labels = torch.cat([labels + B, labels])                  # (2B,)

    return F.cross_entropy(sim, labels)


def train_simclr(corrected_signals, activity_mask, n_epochs=100, progress_cb=None):
    """
    Transductive SimCLR training on the active pixel signals for this recording.

    The encoder is trained from scratch on augmented views of the active pixel
    calcium traces.  No pre-training or labels are required.  The resulting
    h ∈ ℝ¹²⁸ representations capture waveform shape, phase, and amplitude
    structure independently of firing rate.

    Parameters
    ----------
    corrected_signals : (N_total, T) float64 — photobleach-corrected bin traces
    activity_mask     : (H_bin, W_bin) bool
    n_epochs          : int — contrastive training iterations (default 100)
    progress_cb       : callable(epoch: int) or None — called after each epoch

    Returns
    -------
    encoder : SimCLREncoder in eval mode, on CPU
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for SimCLR Graph clustering.\n"
            "Install with:  pip install torch  (CPU-only)\n"
            "or:  pip install torch --index-url https://download.pytorch.org/whl/cu118"
        )

    import torch

    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]

    encoder = SimCLREncoder()

    if len(active_idx) < 2:
        encoder.eval()
        return encoder

    # Prepare signals: (N_active, T) float32, z-scored per signal
    sigs = corrected_signals[active_idx].copy().astype(np.float32)
    means = sigs.mean(axis=1, keepdims=True)
    stds = sigs.std(axis=1, keepdims=True)
    stds[stds < 1e-10] = 1.0
    sigs = (sigs - means) / stds

    T = sigs.shape[1]
    N = len(sigs)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = encoder.to(device)

    optimizer = torch.optim.Adam(encoder.parameters(), lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5
    )

    # Batch size: use all active pixels when they fit in memory (typically < 1000)
    batch_size = min(N, 256)

    encoder.train()
    for epoch in range(n_epochs):
        if N > batch_size:
            idx = np.random.choice(N, size=batch_size, replace=False)
            batch = sigs[idx]
        else:
            batch = sigs

        view_i = calcium_augment(batch, T)
        view_j = calcium_augment(batch, T)

        x_i = torch.from_numpy(view_i).to(device)
        x_j = torch.from_numpy(view_j).to(device)

        z_i = encoder(x_i, project=True)
        z_j = encoder(x_j, project=True)

        loss = _nt_xent_loss(z_i, z_j, temperature=0.5)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if progress_cb is not None:
            progress_cb(epoch + 1)

    encoder.eval()
    # Move back to CPU so downstream numpy ops don't need GPU awareness
    encoder = encoder.cpu()
    return encoder


def build_cosine_affinity_graph(embeddings, active_idx, H_bin, W_bin):
    """
    Build a sparse 4-connected spatial graph weighted by cosine similarity.

    Parameters
    ----------
    embeddings : (N_active, D) float32 — unit-normalised row vectors
    active_idx : (N_active,) int — flat pixel indices
    H_bin, W_bin : grid dimensions

    Returns
    -------
    scipy.sparse.csr_matrix  (N_active × N_active), values ∈ [0, 1]
    """
    N_active = len(active_idx)
    global_to_local = np.full(H_bin * W_bin, -1, dtype=np.int32)
    global_to_local[active_idx] = np.arange(N_active, dtype=np.int32)

    affinity = lil_matrix((N_active, N_active), dtype=np.float32)

    for local_i in range(N_active):
        global_i = int(active_idx[local_i])
        row, col = divmod(global_i, W_bin)

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if not (0 <= nr < H_bin and 0 <= nc < W_bin):
                continue
            global_j = nr * W_bin + nc
            local_j = int(global_to_local[global_j])
            if local_j < 0 or local_j <= local_i:
                continue

            cos_sim = float(np.dot(embeddings[local_i], embeddings[local_j]))
            cos_sim = max(0.0, min(1.0, cos_sim))
            affinity[local_i, local_j] = cos_sim
            affinity[local_j, local_i] = cos_sim

    return csr_matrix(affinity)


def compute_pca_embeddings(corrected_signals, activity_mask, n_components=32):
    """
    PCA-based embedding fallback used when PyTorch/SimCLR is unavailable.

    Computes unit-normalised PCA projections of z-scored active pixel signals.

    Returns
    -------
    embeddings : (N_active, n_components) float32 — unit-normalised
    active_idx : (N_active,) int
    """
    from sklearn.decomposition import PCA

    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]
    N_active = len(active_idx)

    if N_active < 2:
        return np.zeros((N_active, n_components), dtype=np.float32), active_idx

    sigs = corrected_signals[active_idx].copy().astype(np.float32)
    means = sigs.mean(axis=1, keepdims=True)
    stds = sigs.std(axis=1, keepdims=True)
    stds[stds < 1e-10] = 1.0
    sigs = (sigs - means) / stds

    n_comp = min(n_components, N_active - 1, sigs.shape[1])
    if n_comp < 1:
        return np.zeros((N_active, n_components), dtype=np.float32), active_idx

    embeddings = PCA(n_components=n_comp, random_state=42).fit_transform(sigs).astype(np.float32)

    if n_comp < n_components:
        pad = np.zeros((N_active, n_components - n_comp), dtype=np.float32)
        embeddings = np.concatenate([embeddings, pad], axis=1)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms < 1e-10] = 1.0
    embeddings /= norms

    return embeddings, active_idx


def compute_embedding_adjacency(encoder, corrected_signals, activity_mask):
    """
    Build a sparse 4-connected pixel adjacency graph weighted by cosine similarity
    of SimCLR CNN embeddings h_i, h_j.

    Drop-in replacement for compute_ncc_adjacency() — same return signature so
    cluster_ncc_graph() and compute_cluster_ncc_score() work unchanged.

    Parameters
    ----------
    encoder           : trained SimCLREncoder (eval mode, on CPU)
    corrected_signals : (N_total, T) float64
    activity_mask     : (H_bin, W_bin) bool

    Returns
    -------
    affinity   : scipy.sparse.csr_matrix (N_active × N_active), values ∈ [0, 1]
    active_idx : (N_active,) int
    embeddings : (N_active, 128) float32 — unit-normalised CNN representations
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for SimCLR Graph.")

    import torch
    import torch.nn.functional as F

    H_bin, W_bin = activity_mask.shape
    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]
    N_active = len(active_idx)

    if N_active < 2:
        empty_emb = np.zeros((N_active, 128), dtype=np.float32)
        return csr_matrix((max(N_active, 0), max(N_active, 0))), active_idx, empty_emb

    # Get embeddings h ∈ ℝ¹²⁸ for all active pixels
    sigs = corrected_signals[active_idx].copy().astype(np.float32)
    means = sigs.mean(axis=1, keepdims=True)
    stds = sigs.std(axis=1, keepdims=True)
    stds[stds < 1e-10] = 1.0
    sigs = (sigs - means) / stds

    with torch.no_grad():
        x = torch.from_numpy(sigs)
        h = encoder(x, project=False)      # (N_active, 128)
        h = F.normalize(h, dim=1)          # unit vectors → dot = cosine sim
        embeddings = h.numpy()             # (N_active, 128)

    affinity = build_cosine_affinity_graph(embeddings, active_idx, H_bin, W_bin)
    return affinity, active_idx, embeddings
