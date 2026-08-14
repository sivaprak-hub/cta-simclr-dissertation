#!/usr/bin/env bash
# ------------------------------------------------------------
#  CTA-SimCLR launcher — macOS / Linux
#  Run once to set up, then again any time to open the app.
# ------------------------------------------------------------

set -e
cd "$(dirname "$0")"

echo
echo " ============================================================"
echo "  CTA-SimCLR  --  Calcium Transient Analyzer"
echo " ============================================================"
echo

# ---------------------------------------------------------------
# 1. Check Python version
# ---------------------------------------------------------------
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo " ERROR: Python not found."
    echo
    echo " Install Python 3.10–3.12:"
    echo "   macOS:  brew install python@3.11"
    echo "   Ubuntu: sudo apt install python3.11 python3.11-venv"
    echo
    exit 1
fi

PY_VER=$($PYTHON --version 2>&1)
echo " Python found: $PY_VER"
echo

# ---------------------------------------------------------------
# 2. Create virtual environment (only on first run)
# ---------------------------------------------------------------
if [ ! -f "venv/bin/activate" ]; then
    echo " Creating virtual environment..."
    $PYTHON -m venv venv
    echo " Done."
    echo
fi

# ---------------------------------------------------------------
# 3. Activate
# ---------------------------------------------------------------
# shellcheck disable=SC1091
source venv/bin/activate

# ---------------------------------------------------------------
# 4. Install / update dependencies
# ---------------------------------------------------------------
echo " Checking dependencies (only downloads on first run)..."
echo

pip install --quiet --upgrade pip

pip install --quiet \
    numpy \
    pandas \
    scipy \
    scikit-image \
    scikit-learn \
    tifffile \
    hdbscan \
    networkx \
    python-louvain \
    napari \
    qtpy \
    PyQt5 \
    matplotlib

# CPU-only PyTorch
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

echo " Dependencies OK."
echo

# ---------------------------------------------------------------
# 5. Launch
# ---------------------------------------------------------------
echo " Starting CTA-SimCLR..."
echo

python launch.py

STATUS=$?
if [ $STATUS -ne 0 ]; then
    echo
    echo " ============================================================"
    echo "  Something went wrong. Check the error above."
    echo "  See HOW_TO_RUN.md for common fixes."
    echo " ============================================================"
    echo
    exit $STATUS
fi
