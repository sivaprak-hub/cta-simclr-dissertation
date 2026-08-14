# CTA-SimCLR — Calcium Transient Analyzer with Contrastive Learning

A napari plugin that analyses fluorescence calcium imaging data using three clustering methods running in parallel. Load a recording, hit Run, and get cluster maps, kinetic features, and calcium traces — all in one window.

---

## Getting started in 30 seconds

**Windows** — double-click `launch/run.bat`

**macOS / Linux:**
```bash
cd launch
chmod +x run.sh
./run.sh
```

That's it. The first run installs everything (~5–15 minutes for downloads). After that, it opens in a few seconds every time.

The only thing you need installed beforehand is **Python 3.10, 3.11, or 3.12**. Get it from [python.org](https://www.python.org/downloads/) if you don't have it. On Windows, make sure to tick *Add Python to PATH* during installation.

---

## Related: napari-cta (base version on PyPI)

The base version of this tool — without the SimCLR contrastive learning — is published as a proper napari plugin:

**[napari-cta on PyPI](https://pypi.org/project/napari-cta/)** — install it with:
```bash
pip install napari-cta
```

This dissertation codebase extends napari-cta with:
- Self-supervised contrastive learning (SimCLR) for richer signal embeddings
- Three simultaneous clustering methods (HDBSCAN, NCC Graph, SimCLR Graph)
- Comparative cluster quality scores
- PCA fallback when PyTorch isn't available

If you just want calcium kinetics without the ML clustering, `napari-cta` is the lighter install.

---

## What it does

Once analysis is running, three methods run back-to-back and each produces its own cluster map:

| Method | How it works | Quality score shown |
|---|---|---|
| **HDBSCAN** | Clusters pixels by pulsatility, frequency, amplitude, phase, and duty cycle | — |
| **NCC Graph** | Builds a pixel adjacency graph weighted by cross-correlation, then Louvain community detection | Intra-cluster NCC score |
| **SimCLR Graph** | Trains a 1D CNN on augmented signal views (contrastive learning), builds a cosine similarity graph, then Louvain | Intra-cluster embedding score |

All three cluster maps appear as named layers in the napari viewer so you can toggle between them and compare.

---

## How to use the app

1. Open it (see Getting started above)
2. Click **Open File** — select a `.tif` or `.tiff` recording (T × H × W time series)
3. Set the frame rate (FPS or total duration) and spatial bin size
4. Click **Run Analysis** — the progress bar walks through: load → preprocess → beat detection → HDBSCAN → NCC clustering → SimCLR training → done
5. Three cluster overlay layers appear in the napari layer panel — `Clusters (HDBSCAN)`, `Clusters (NCC)`, `Clusters (SimCLR)`
6. Click anywhere on the image to select a cell — its calcium trace appears in the bottom panel
7. Use **Random Sample** to auto-pick a spread of active pixels
8. The metrics table shows BPM, amplitude, rise time, decay time, and calcium transient duration for each selected cell
9. Click **Save & Next** to lock in the current file's cells and move to the next file in the queue
10. When all files are done, **Export Master** saves everything to Excel

---

## Requirements

- Python 3.10, 3.11, or 3.12 (3.13 not yet supported — napari dependency lag)
- ~2 GB disk space for the virtual environment
- Internet connection on first run
- For GPU: NVIDIA card with CUDA 11.8+ (optional — see below)

Core dependencies installed automatically by the launch scripts:

```
numpy  pandas  scipy  scikit-image  scikit-learn
tifffile  hdbscan  networkx  python-louvain
napari  qtpy  PyQt5  matplotlib  torch (CPU)
```

---

## GPU acceleration (optional)

The scripts install CPU-only PyTorch by default. SimCLR training on CPU takes 20–60 seconds for typical recordings — usually fine. If you want faster training on an NVIDIA GPU:

```bash
# Activate the venv first, then:
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Replace `cu118` with `cu121` for CUDA 12.1. Check your version with `nvidia-smi`.

---

## Code structure

```
Dissertation_CodeBase/
├── launch/
│   ├── run.bat         Windows one-click launcher
│   ├── run.sh          macOS / Linux launcher
│   ├── launch.py       Python entry point
│   └── how_to_run.md   More detailed setup and troubleshooting guide
│
└── code/
    ├── backend/
    │   ├── io.py           File loading — TIFF, VSI, raw ETS binary format
    │   ├── processing.py   Spatial binning, photobleach correction
    │   ├── kinetics.py     Beat detection, rise/decay time, BPM, calcium duration
    │   ├── spatial.py      Activation maps, NCC adjacency matrix, Louvain clustering
    │   ├── simclr.py       1D CNN encoder, NT-Xent contrastive training, PCA fallback
    │   └── workers.py      QThread workers — keeps the UI responsive during analysis
    │
    └── widget/
        ├── styles.py       Dark and light theme stylesheets
        ├── components.py   Shared widgets (collapsible sections, floating graph window)
        ├── controls.py     Main CTA Controls panel — file queue, params, layer controls
        └── results.py      Traces plot and kinetic metrics table
```

The `backend/` and `widget/` packages are independent — you can import and use the analysis functions in a script without touching the UI at all:

```python
import sys
sys.path.insert(0, '/path/to/Dissertation_CodeBase')

from code.backend.io import load_image
from code.backend.processing import preprocess_stack, correct_photobleach
from code.backend.kinetics import detect_beats, extract_beat_averaged_features
from code.backend.simclr import train_simclr, compute_embedding_adjacency
```

---

## Troubleshooting

**napari crashes on startup** — Qt backend issue. Activate the venv and try `pip install PyQt6`, then re-run.

**"module not found" errors** — Delete `launch/venv/` and re-run the script to reinstall from scratch.

**App opens but no cluster maps appear** — Make sure the recording has at least a few frames and the FPS / duration is set correctly before hitting Run.

**VSI files not loading** — Use the built-in VSI converter (in the app) to convert to TIFF first. Alternatively, install `aicsimageio`: `pip install aicsimageio`.

---

## Key algorithm parameters

| Parameter | Default | Where to change |
|---|---|---|
| Spatial bin size | 4 px | UI spinner |
| Activity threshold | Otsu automatic | `backend/processing.py` |
| HDBSCAN min cluster size | `max(3, N // 15)` | `backend/spatial.py` |
| Louvain resolution | 1.0 | `backend/spatial.py` |
| SimCLR epochs | 100 | UI spinner |
| SimCLR batch size | `min(N, 256)` | `backend/simclr.py` |
| NT-Xent temperature τ | 0.5 | `backend/simclr.py` |
| Adam learning rate | 3 × 10⁻⁴ | `backend/simclr.py` |

---

## License

MIT
