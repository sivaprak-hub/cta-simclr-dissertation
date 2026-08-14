# How to Run CTA-SimCLR

This is the quickest path from a fresh machine to the app running. No prior setup needed — the scripts handle everything.

---

## The short version

**Windows:** double-click `run.bat`

**macOS / Linux:** open a terminal in this folder and run:
```bash
chmod +x run.sh
./run.sh
```

The first time takes a while (5–15 minutes, depending on your internet) because it downloads PyTorch and napari. After that, it opens in a few seconds.

---

## What you actually need installed beforehand

Just **Python 3.10, 3.11, or 3.12**. That's it.

Check what you have with:
```
python --version
```

If it says 3.10.x, 3.11.x, or 3.12.x, you're good. If Python isn't found at all, grab it from [python.org](https://www.python.org/downloads/). On Windows, tick "Add Python to PATH" during installation — if you miss that, the script won't be able to find it.

Python 3.13 isn't supported yet. napari has a dependency that's still catching up.

---

## What the script does step by step

1. Finds your Python installation
2. Creates a virtual environment at `launch/venv/` (isolated from your system Python — won't break anything else)
3. Installs all the packages: numpy, scipy, scikit-learn, hdbscan, networkx, napari, PyTorch, matplotlib, and a few others
4. Opens the app

The venv only gets created once. Subsequent runs skip straight to step 4.

---

## Once the app is open

The napari viewer opens with the **CTA Controls** panel on the right side. From there:

1. Click **Open File** and pick a `.tif` or `.tiff` recording (time series stack, T × H × W)
2. Set the acquisition frame rate (or total duration) and the spatial bin size
3. Hit **Run Analysis** — the progress bar tracks: preprocessing → photobleach correction → beat detection → HDBSCAN → NCC graph clustering → SimCLR training
4. Three overlay layers appear in the napari layer panel: `Clusters (HDBSCAN)`, `Clusters (NCC)`, `Clusters (SimCLR)` — toggle between them to compare
5. Click anywhere on the image to select a cell and see its calcium trace in the bottom panel
6. Use **Random Sample** to auto-select a spread of active pixels
7. When you're happy, click **Save & Next** to queue the cell metrics

The panel at the bottom shows the calcium traces and a table of kinetic features (BPM, amplitude, rise/decay times) for the selected cells.

---

## If something breaks

**Script fails with "Python not found"**

Install Python from python.org, making sure the PATH option is ticked. On Windows, you may need to restart the terminal or your computer after installation.

**napari window doesn't open / crashes immediately**

Most likely a Qt backend issue. Activate the venv manually and try installing an alternative:
```bash
# Windows
venv\Scripts\activate
pip install PyQt6

# macOS / Linux
source venv/bin/activate
pip install PyQt6
```
Then run the script again.

**Import errors or "module not found" at startup**

Delete the `venv/` folder and re-run the script. It'll rebuild from scratch. This also fixes issues where a partial install got interrupted.

**SimCLR training is slow**

Without a GPU, training 100 epochs usually takes 20–60 seconds depending on how many active pixels are in the recording. This is normal. You can reduce the epoch count in the UI — even 30 epochs typically gives decent embeddings for clustering.

**Out of memory during analysis**

The spatial binning parameter controls how aggressively the image is downsampled before analysis. The default is 4 px. Increase it to 8 or 16 for very large recordings to reduce memory usage.

---

## Getting GPU acceleration (optional)

The scripts install CPU-only PyTorch to keep the download manageable. If you have an NVIDIA card and want faster SimCLR training:

Activate the venv and run:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Replace `cu118` with `cu121` if you have CUDA 12.1. Check your CUDA version with `nvidia-smi`.

---

## Where the code lives

If you want to poke around or modify anything:

```
Dissertation_CodeBase/
├── launch/
│   ├── run.bat         ← Windows launcher (you're here)
│   ├── run.sh          ← macOS / Linux launcher
│   ├── launch.py       ← Python entry point
│   └── how_to_run.md   ← this file
└── code/
    ├── backend/
    │   ├── io.py           file loading (TIFF, VSI, ETS binary format)
    │   ├── processing.py   binning, photobleach correction
    │   ├── kinetics.py     beat detection, rise/decay time extraction
    │   ├── spatial.py      activation maps, NCC adjacency, Louvain clustering
    │   ├── simclr.py       the 1D CNN encoder, contrastive training, PCA fallback
    │   └── workers.py      background QThread workers (keeps the UI responsive)
    └── widget/
        ├── styles.py       dark/light theme stylesheets
        ├── components.py   reusable widgets (collapsible sections, graph window)
        ├── controls.py     the main CTA Controls panel
        └── results.py      traces plot and metrics table
```

The backend and widget are completely separate — you can import and test the analysis functions without ever touching the UI.

---

## Tested on

- Windows 11, Python 3.11, PyQt5, CPU torch
- Ubuntu 22.04, Python 3.10, PyQt5, CUDA 11.8
