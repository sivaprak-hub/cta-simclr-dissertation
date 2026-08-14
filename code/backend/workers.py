import os
import traceback
import numpy as np
import pandas as pd
import tifffile
from qtpy.QtCore import QThread, Signal

from .io import load_image
from .processing import (preprocess_stack, correct_photobleach,
                          compute_pulsatility_map, compute_activity_mask,
                          compute_reference_trace)
from .kinetics import (detect_beats, extract_detailed_features,
                        extract_beat_averaged_features, calculate_synchronicity)
from .spatial import (compute_activation_time_map, extract_spatiotemporal_features,
                       cluster_spatiotemporal, compute_ncc_adjacency,
                       cluster_ncc_graph, compute_cluster_ncc_score)
from .simclr import (TORCH_AVAILABLE, train_simclr, compute_embedding_adjacency,
                      compute_pca_embeddings, build_cosine_affinity_graph)


class AnalysisWorker(QThread):
    finished = Signal(dict)
    error = Signal(str)
    progress = Signal(int)

    def __init__(self, file_path, params):
        super().__init__()
        self.path = file_path
        self.params = params

    def run(self):
        try:
            self.progress.emit(10)
            raw_stack = load_image(self.path)

            if raw_stack.ndim == 2:
                raw_stack = raw_stack[np.newaxis, ...]

            T_raw, H_raw, W_raw = raw_stack.shape

            is_fps = self.params.get('use_fps', False)
            if is_fps:
                fps = self.params.get('val', 10.0)
                total_duration = T_raw / fps
            else:
                total_duration = self.params.get('val', 30.0)
                fps = T_raw / total_duration

            self.progress.emit(20)
            binned_stack = preprocess_stack(raw_stack, self.params['binSize'])

            T_bin, H_bin, W_bin = binned_stack.shape
            fps_bin = T_bin / total_duration
            time_stamps = np.linspace(0, total_duration, T_bin)

            self.progress.emit(30)
            raw_signals = binned_stack.reshape(T_bin, -1).T
            corrected_signals = correct_photobleach(raw_signals, time_stamps,
                                                     self.params['model'])

            self.progress.emit(50)

            nan_frac = np.mean(~np.isfinite(corrected_signals))
            if nan_frac > 0.9:
                raise ValueError(
                    "Corrected signals are mostly NaN/Inf. "
                    "Check that the file has valid pixel values and FPS is set correctly."
                )
            corrected_signals = np.nan_to_num(corrected_signals, nan=0.0, posinf=0.0, neginf=0.0)

            pulsatility_map, filtered_traces = compute_pulsatility_map(
                corrected_signals, H_bin, W_bin, T_bin, fps_bin
            )
            activity_mask = compute_activity_mask(pulsatility_map)

            reference_trace = compute_reference_trace(corrected_signals, activity_mask)
            beat_peaks = detect_beats(reference_trace, time_stamps, fps_bin)

            self.progress.emit(65)

            activation_map = compute_activation_time_map(
                corrected_signals, activity_mask, beat_peaks, time_stamps, fps_bin
            )

            features, active_idx = extract_spatiotemporal_features(
                corrected_signals, filtered_traces, activity_mask,
                beat_peaks, time_stamps, fps_bin
            )

            self.progress.emit(75)

            # ── Clustering: always run all three methods ─────────────────────
            n_total = H_bin * W_bin
            n_epochs = self.params.get('n_simclr_epochs', 100)
            ncc_score = None
            emb_score = None

            def _make_clu_map(labels_full):
                m = np.zeros(n_total, dtype=int)
                for idx in active_idx:
                    lbl = labels_full[idx]
                    m[idx] = 1 if lbl == -1 else lbl + 2
                return m.reshape(H_bin, W_bin)

            # --- HDBSCAN ---
            labels_hdbscan = cluster_spatiotemporal(features, active_idx, n_total)
            clu_map_hdbscan = _make_clu_map(labels_hdbscan)
            self.progress.emit(79)

            # --- NCC Graph ---
            labels_ncc = labels_hdbscan.copy()
            clu_map_ncc = clu_map_hdbscan.copy()
            ncc_err = None
            if len(active_idx) >= 2:
                try:
                    ncc_matrix, _ = compute_ncc_adjacency(corrected_signals, activity_mask)
                    labels_ncc = cluster_ncc_graph(ncc_matrix, active_idx, n_total)
                    clu_map_ncc = _make_clu_map(labels_ncc)
                    if len(active_idx) > 0:
                        ncc_score = compute_cluster_ncc_score(ncc_matrix, labels_ncc[active_idx])
                except Exception as e:
                    print(f"\n[CTA-NCC] NCC clustering failed: {e}")
                    traceback.print_exc()
                    ncc_err = str(e)
            self.progress.emit(88)

            # --- SimCLR Graph ---
            labels_simclr = labels_ncc.copy()
            clu_map_simclr = clu_map_ncc.copy()
            embeddings_array = None
            simclr_err = None
            if TORCH_AVAILABLE and len(active_idx) >= 2:
                try:
                    def _simclr_progress(epoch):
                        self.progress.emit(88 + int(epoch / max(n_epochs, 1) * 11))

                    encoder = train_simclr(
                        corrected_signals, activity_mask, n_epochs, _simclr_progress
                    )
                    emb_matrix, _, embeddings_array = compute_embedding_adjacency(
                        encoder, corrected_signals, activity_mask
                    )
                    labels_simclr = cluster_ncc_graph(emb_matrix, active_idx, n_total)
                    clu_map_simclr = _make_clu_map(labels_simclr)
                    if len(active_idx) > 0:
                        emb_score = compute_cluster_ncc_score(emb_matrix, labels_simclr[active_idx])
                except Exception as e:
                    print(f"\n[CTA-SimCLR] SimCLR clustering failed: {e}")
                    traceback.print_exc()
                    simclr_err = str(e)

            # PCA fallback: runs when SimCLR didn't produce a score (torch absent or failed)
            if emb_score is None and len(active_idx) >= 2:
                try:
                    embeddings_array, _ = compute_pca_embeddings(corrected_signals, activity_mask)
                    H_f, W_f = activity_mask.shape
                    emb_matrix_pca = build_cosine_affinity_graph(embeddings_array, active_idx, H_f, W_f)
                    labels_simclr = cluster_ncc_graph(emb_matrix_pca, active_idx, n_total)
                    clu_map_simclr = _make_clu_map(labels_simclr)
                    if len(active_idx) > 0:
                        emb_score = compute_cluster_ncc_score(emb_matrix_pca, labels_simclr[active_idx])
                    simclr_err = None  # fallback succeeded — clear any prior error
                except Exception as e:
                    print(f"\n[CTA-PCA] PCA embedding fallback failed: {e}")
                    traceback.print_exc()

            self.progress.emit(99)

            # primary labels for activity-mask-based operations (e.g. random_sample)
            labels_full = labels_hdbscan
            clu_map = clu_map_hdbscan   # kept for backward compat

            active_filtered = filtered_traces[active_idx] if len(active_idx) > 0 \
                              else filtered_traces[:0]
            sync_index = calculate_synchronicity(active_filtered) if len(active_idx) > 1 else 1.0

            self.progress.emit(100)

            self.finished.emit({
                'clu_map':           clu_map,            # backward compat (HDBSCAN)
                'clu_map_hdbscan':   clu_map_hdbscan,
                'clu_map_ncc':       clu_map_ncc,
                'clu_map_simclr':    clu_map_simclr,
                'labels':            labels_full,
                'labels_hdbscan':    labels_hdbscan,
                'labels_ncc':        labels_ncc,
                'labels_simclr':     labels_simclr,
                'raw_signals':       raw_signals,
                'corrected_signals': corrected_signals,
                'filtered_traces':   filtered_traces,
                'time':              time_stamps,
                'dims':              (H_bin, W_bin),
                'activity_mask':     activity_mask,
                'pulsatility_map':   pulsatility_map,
                'activation_map':    activation_map,
                'beat_peaks':        beat_peaks,
                'reference_trace':   reference_trace,
                'sync_index':        sync_index,
                'beat_count':        len(beat_peaks),
                'cluster_method':    'All',
                'ncc_score':         ncc_score,
                'emb_score':         emb_score,
                'embeddings':        embeddings_array,
                'ncc_error':         ncc_err,
                'simclr_error':      simclr_err,
            })

        except Exception as e:
            print("\n CRASH IN BACKGROUND THREAD:")
            traceback.print_exc()
            self.error.emit(str(e))


class BatchWorker(QThread):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(int)
    file_progress = Signal(str)

    def __init__(self, file_paths, params):
        super().__init__()
        self.file_paths = file_paths
        self.params = params

    def run(self):
        all_rows = []
        total_files = len(self.file_paths)
        samples_per_file = self.params.get('batch_samples', 10)

        for f_idx, path in enumerate(self.file_paths):
            try:
                fname = os.path.basename(path)
                self.file_progress.emit(f"Processing {f_idx + 1}/{total_files}: {fname}")

                raw_stack = load_image(path)
                if raw_stack.ndim == 2:
                    raw_stack = raw_stack[np.newaxis, ...]

                fps = self.params.get('val', 10.0)
                is_fps = self.params.get('use_fps', True)
                if path.lower().endswith(('.tif', '.tiff')):
                    try:
                        with tifffile.TiffFile(path) as tif:
                            ij_meta = tif.imagej_metadata or {}
                            if 'finterval' in ij_meta and ij_meta['finterval'] > 0:
                                fps = 1.0 / ij_meta['finterval']
                                is_fps = True
                    except Exception:
                        pass

                T_raw = raw_stack.shape[0]
                total_duration = T_raw / fps if is_fps else self.params.get('val', 30.0)

                T, H, W = raw_stack.shape
                b_size = 32 if max(H, W) >= 1024 else 16

                binned_stack = preprocess_stack(raw_stack, b_size)

                T_bin, H_bin, W_bin = binned_stack.shape
                fps_bin = T_bin / total_duration
                time_stamps = np.linspace(0, total_duration, T_bin)

                raw_signals = binned_stack.reshape(T_bin, -1).T
                corrected_signals = correct_photobleach(raw_signals, time_stamps, 'Boundary')

                pulsatility_map, _ = compute_pulsatility_map(
                    corrected_signals, H_bin, W_bin, T_bin, fps_bin
                )
                activity_mask = compute_activity_mask(pulsatility_map)
                active_idx = np.where(activity_mask.flatten())[0]

                if len(active_idx) == 0:
                    continue

                valid_sigs = corrected_signals[active_idx]
                amps = np.max(valid_sigs, axis=1) - np.min(valid_sigs, axis=1)
                weights = amps ** 2
                probs = weights / np.sum(weights) if np.sum(weights) > 0 else None

                n_choose = min(samples_per_file, len(active_idx))
                chosen = np.random.choice(active_idx, size=n_choose, replace=False, p=probs)

                for idx in chosen:
                    m = extract_detailed_features(time_stamps, corrected_signals[idx])
                    if m:
                        y, x = divmod(int(idx), W_bin)
                        m.update({
                            'Filename':    fname,
                            'X (Binned)': x,
                            'Y (Binned)': y,
                            'ID':          idx,
                        })
                        all_rows.append(m)

                self.progress.emit(int(((f_idx + 1) / total_files) * 100))

            except Exception as e:
                print(f"Error processing {path}: {e}")
                continue

        df = pd.DataFrame(all_rows)
        if not df.empty:
            priority = ['Filename', 'ID', 'X (Binned)', 'Y (Binned)']
            rest = [c for c in df.columns if c not in priority]
            df = df[priority + rest]

        self.finished.emit(df)
