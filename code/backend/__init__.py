"""CTA-SimCLR backend package."""

from .io import load_image, convert_single_vsi, read_file_timing, save_fps_sidecar
from .processing import (preprocess_stack, correct_photobleach,
                          compute_pulsatility_map, compute_activity_mask,
                          compute_reference_trace)
from .kinetics import (detect_beats, get_time_at_level,
                        extract_detailed_features, _fit_decay_tau,
                        extract_beat_averaged_features, calculate_synchronicity)
from .spatial import (compute_activation_time_map, extract_spatiotemporal_features,
                       cluster_spatiotemporal, compute_ncc_adjacency,
                       cluster_ncc_graph, compute_cluster_ncc_score)
from .simclr import (TORCH_AVAILABLE, SimCLREncoder, calcium_augment,
                      train_simclr, build_cosine_affinity_graph,
                      compute_pca_embeddings, compute_embedding_adjacency)
from .workers import AnalysisWorker, BatchWorker

__all__ = [
    'load_image', 'convert_single_vsi', 'read_file_timing', 'save_fps_sidecar',
    'preprocess_stack', 'correct_photobleach',
    'compute_pulsatility_map', 'compute_activity_mask', 'compute_reference_trace',
    'detect_beats', 'get_time_at_level',
    'extract_detailed_features', '_fit_decay_tau',
    'extract_beat_averaged_features', 'calculate_synchronicity',
    'compute_activation_time_map', 'extract_spatiotemporal_features',
    'cluster_spatiotemporal', 'compute_ncc_adjacency',
    'cluster_ncc_graph', 'compute_cluster_ncc_score',
    'TORCH_AVAILABLE', 'SimCLREncoder', 'calcium_augment',
    'train_simclr', 'build_cosine_affinity_graph',
    'compute_pca_embeddings', 'compute_embedding_adjacency',
    'AnalysisWorker', 'BatchWorker',
]
