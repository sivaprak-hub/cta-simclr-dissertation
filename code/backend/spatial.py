import numpy as np
from scipy.signal import correlate, hilbert
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.preprocessing import StandardScaler


def compute_activation_time_map(corrected_signals, activity_mask, beat_peaks,
                                 time_stamps, fps_eff):
    H_bin, W_bin = activity_mask.shape
    N = H_bin * W_bin
    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]

    if len(beat_peaks) == 0 or len(active_idx) == 0:
        return np.full((H_bin, W_bin), np.nan)

    lookback = int(fps_eff * 3.0)

    beat_maps = []
    for peak_idx in beat_peaks:
        start = max(0, peak_idx - lookback)
        act_times = np.full(N, np.nan)

        for i in active_idx:
            seg = corrected_signals[i, start: peak_idx + 1]
            if len(seg) < 2:
                continue

            peak_val = seg[-1]
            baseline = np.min(seg)
            amp = peak_val - baseline
            if amp < 1e-6:
                continue

            threshold = baseline + 0.5 * amp
            matches = np.where(seg >= threshold)[0]
            if len(matches) == 0:
                continue

            i_cross = matches[0]
            if i_cross == 0:
                act_times[i] = time_stamps[start]
            else:
                y1, y2 = seg[i_cross - 1], seg[i_cross]
                t1 = time_stamps[start + i_cross - 1]
                t2 = time_stamps[start + i_cross]
                if y2 > y1:
                    frac = (threshold - y1) / (y2 - y1)
                    act_times[i] = t1 + frac * (t2 - t1)
                else:
                    act_times[i] = t1

        if len(act_times[~np.isnan(act_times)]) > 0:
            act_times -= np.nanmin(act_times)

        beat_maps.append(act_times.reshape(H_bin, W_bin))

    mean_map = np.nanmean(np.array(beat_maps), axis=0)
    return mean_map * 1000.0


def extract_spatiotemporal_features(corrected_signals, filtered_traces,
                                     activity_mask, beat_peaks, time_stamps, fps_eff):
    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]

    if len(active_idx) == 0:
        return np.array([]), active_idx

    T = corrected_signals.shape[1]
    dt = (time_stamps[-1] - time_stamps[0]) / max(T - 1, 1)
    freqs = np.fft.rfftfreq(T, d=dt)
    band = (freqs >= 0.3) & (freqs <= 5.0)
    win = max(int(fps_eff * 1.5), 3)

    features = []
    for i in active_idx:
        sig = corrected_signals[i]
        filt = filtered_traces[i]

        puls = float(np.var(filt))

        fft_mag = np.abs(np.fft.rfft(filt))
        dom_freq = float(freqs[band][np.argmax(fft_mag[band])]) \
                   if np.any(band) and np.any(fft_mag[band] > 0) else 0.0

        if len(beat_peaks) > 0:
            amps = [float(sig[p] - np.min(sig[max(0, p - win): p + 1])) for p in beat_peaks]
            mean_amp = float(np.mean(amps))
        else:
            mean_amp = float(np.max(sig) - np.min(sig))

        try:
            phase_offset = float(np.mean(np.angle(hilbert(filt))))
        except Exception:
            phase_offset = 0.0

        sr = np.max(sig) - np.min(sig)
        duty = float(np.mean(sig > (np.min(sig) + 0.5 * sr))) if sr > 1e-6 else 0.0

        features.append([puls, dom_freq, mean_amp, phase_offset, duty])

    return np.array(features, dtype=np.float64), active_idx


def cluster_spatiotemporal(features, active_idx, total_bins):
    """HDBSCAN clustering on hand-crafted spatiotemporal features (baseline method)."""
    labels_full = np.full(total_bins, -2, dtype=int)

    if len(features) < 3:
        return labels_full

    col_std = np.std(features, axis=0)
    good_cols = col_std > 1e-10
    if not np.any(good_cols):
        labels_full[active_idx] = 0
        return labels_full

    feat_valid = features[:, good_cols]
    feat_scaled = StandardScaler().fit_transform(feat_valid)
    feat_scaled = np.nan_to_num(feat_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        import hdbscan
        min_size = max(3, len(feat_scaled) // 15)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_size, min_samples=2)
        labels = clusterer.fit_predict(feat_scaled)
    except ImportError:
        from sklearn.cluster import KMeans
        n_c = min(4, max(2, len(feat_scaled) // 5))
        labels = KMeans(n_clusters=n_c, n_init=10, random_state=42).fit_predict(feat_scaled)

    labels_full[active_idx] = labels
    return labels_full


def compute_ncc_adjacency(corrected_signals, activity_mask, max_lag_fraction=0.25):
    """
    Build a sparse 4-connected pixel adjacency graph weighted by peak normalised
    cross-correlation (NCC).

    Signals are L2-normalised (zero-mean, unit-norm) before correlation so that:
      - Identical signals  → NCC = 1.0
      - Orthogonal signals → NCC = 0.0
      - Anti-correlated    → NCC < 0, clipped to 0 (not connected)

    Returns
    -------
    affinity  : scipy.sparse.csr_matrix (N_active × N_active), values ∈ [0, 1]
    active_idx : (N_active,) int
    """
    H_bin, W_bin = activity_mask.shape
    mask_flat = activity_mask.flatten()
    active_idx = np.where(mask_flat)[0]
    N_active = len(active_idx)

    if N_active < 2:
        return csr_matrix((max(N_active, 0), max(N_active, 0))), active_idx

    global_to_local = np.full(H_bin * W_bin, -1, dtype=np.int32)
    global_to_local[active_idx] = np.arange(N_active, dtype=np.int32)

    T = corrected_signals.shape[1]
    max_lag = max(1, int(T * max_lag_fraction))

    sigs = corrected_signals[active_idx].copy().astype(np.float64)
    sigs -= sigs.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(sigs, axis=1, keepdims=True)
    norms[norms < 1e-10] = 1.0
    sigs /= norms

    affinity = lil_matrix((N_active, N_active), dtype=np.float32)
    center = T - 1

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

            cc = correlate(sigs[local_i], sigs[local_j], mode='full', method='fft')
            window = cc[center - max_lag: center + max_lag + 1]
            ncc_val = float(np.max(window))
            ncc_val = max(0.0, min(1.0, ncc_val))

            affinity[local_i, local_j] = ncc_val
            affinity[local_j, local_i] = ncc_val

    return csr_matrix(affinity), active_idx


def cluster_ncc_graph(ncc_matrix, active_idx, total_bins, resolution=1.0):
    """
    Apply Louvain community detection on the NCC (or embedding) similarity graph.

    Fallback cascade: Louvain → Spectral → HDBSCAN → single cluster.

    Label conventions: -2=inactive, 0,1,2...=community IDs.
    """
    labels_full = np.full(total_bins, -2, dtype=int)
    N = len(active_idx)

    if N == 0:
        return labels_full
    if N == 1:
        labels_full[active_idx[0]] = 0
        return labels_full

    # ── Attempt 1: Louvain ────────────────────────────────────────────────────
    try:
        import networkx as nx
        import community as community_louvain

        G = nx.from_scipy_sparse_array(ncc_matrix, edge_attribute='weight')
        partition = community_louvain.best_partition(
            G, weight='weight', resolution=resolution, random_state=42
        )
        labels = np.array([partition.get(i, 0) for i in range(N)], dtype=int)
        labels_full[active_idx] = labels
        return labels_full
    except Exception:
        pass

    # ── Attempt 2: Spectral clustering ───────────────────────────────────────
    try:
        from sklearn.cluster import SpectralClustering
        dense = np.clip(ncc_matrix.toarray(), 0.0, 1.0).astype(np.float64)
        n_c = min(8, max(2, N // 10))
        sc = SpectralClustering(
            n_clusters=n_c, affinity='precomputed',
            assign_labels='kmeans', random_state=42, n_init=10
        )
        labels = sc.fit_predict(dense)
        labels_full[active_idx] = labels
        return labels_full
    except Exception:
        pass

    # ── Attempt 3: HDBSCAN ───────────────────────────────────────────────────
    try:
        import hdbscan
        dense = np.clip(ncc_matrix.toarray(), 0.0, 1.0).astype(np.float64)
        dist = 1.0 - dense
        np.fill_diagonal(dist, 0.0)
        min_s = max(3, N // 15)
        labels = hdbscan.HDBSCAN(
            metric='precomputed', min_cluster_size=min_s, min_samples=2
        ).fit_predict(dist)
        labels[labels == -1] = labels.max() + 1
        labels_full[active_idx] = labels
        return labels_full
    except Exception:
        pass

    labels_full[active_idx] = 0
    return labels_full


def compute_cluster_ncc_score(ncc_matrix, labels_local):
    """
    Mean intra-cluster edge weight — quality metric for graph-based clustering.
    Works for both NCC Graph (NCC weights) and SimCLR Graph (cosine similarity weights).

    Returns score ∈ [0, 1].
    """
    if ncc_matrix.nnz == 0:
        return 0.0

    cx = ncc_matrix.tocoo()
    rows = cx.row
    cols = cx.col
    vals = cx.data

    mask = labels_local[rows] == labels_local[cols]
    if not np.any(mask):
        return 0.0

    return float(np.mean(vals[mask]))
