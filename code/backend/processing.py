import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from skimage.measure import block_reduce
from skimage.filters import threshold_otsu


def _bleach_envelope(sig):
    n = len(sig)
    win = max(n // 8, 3)
    return np.array([
        np.percentile(sig[max(0, i - win // 2): i + win // 2 + 1], 10)
        for i in range(n)
    ])


def _single_exp(t, a, tau, c):
    tau = max(tau, 1e-5)
    return a * np.exp(-np.clip(t / tau, 0, 700)) + c


def preprocess_stack(raw_stack, bin_size):
    """Normalise and spatially bin a raw (T, H, W) fluorescence stack."""
    T, H, W = raw_stack.shape
    sample = raw_stack[:min(16, T)]
    hmin, hmax = np.percentile(sample, [0.4, 99.6])
    if hmax <= hmin:
        hmax = hmin + 1.0
    stack = np.clip(raw_stack, hmin, hmax)
    stack = (stack - hmin) / (hmax - hmin) * 255.0
    sigma = H / 204.8
    frames = [block_reduce(gaussian_filter(f, sigma), (bin_size, bin_size), np.mean)
              for f in stack]
    return np.array(frames)


def correct_photobleach(raw_signals, time_stamps, model='Boundary'):
    """Subtract a per-signal photobleach baseline.

    model='Single Exp' fits an exponential decay; 'Boundary' uses a
    moving-minimum envelope interpolated at local troughs.
    """
    T = raw_signals.shape[1]
    total_duration = float(time_stamps[-1])
    corrected = np.zeros_like(raw_signals)
    for i, sig in enumerate(raw_signals):
        try:
            if model == 'Single Exp':
                env = _bleach_envelope(sig)
                try:
                    a0 = max(float(env[0] - env[-1]), 1e-3)
                    p0 = [a0, total_duration / 3.0, float(env[-1])]
                    popt, _ = curve_fit(
                        _single_exp, time_stamps, env, p0=p0, maxfev=2000,
                        bounds=([0, 1e-5, -np.inf], [np.inf, np.inf, np.inf]),
                    )
                    baseline = _single_exp(time_stamps, *popt)
                except Exception:
                    baseline = env
            else:
                min_idx, _ = find_peaks(-sig, distance=max(5, len(sig) // 10))
                if len(min_idx) > 1:
                    f_i = interp1d(time_stamps[min_idx], sig[min_idx],
                                   kind='linear', fill_value="extrapolate")
                    baseline = f_i(time_stamps)
                else:
                    baseline = _bleach_envelope(sig)
            baseline = np.minimum(baseline, sig)
            corrected[i] = sig - baseline
        except Exception:
            corrected[i] = sig - np.min(sig)
    return corrected


def compute_pulsatility_map(corrected_signals, H_bin, W_bin, T_bin, fps_eff):
    f_low = 0.3
    f_high = 5.0
    nyq = fps_eff / 2.0
    fh = min(f_high, nyq * 0.9)

    filtered_traces = corrected_signals.copy()

    if f_low < fh and nyq > f_low:
        try:
            from scipy.signal import butter, sosfiltfilt
            sos = butter(4, [f_low / nyq, fh / nyq], btype='band', output='sos')
            tmp = np.zeros_like(corrected_signals)
            n_ok = 0
            for i in range(len(corrected_signals)):
                try:
                    tmp[i] = sosfiltfilt(sos, corrected_signals[i])
                    n_ok += 1
                except Exception:
                    tmp[i] = corrected_signals[i]
            if n_ok > 0:
                filtered_traces = tmp
        except Exception:
            pass

    pulsatility_map = np.var(filtered_traces, axis=1).reshape(H_bin, W_bin)
    return pulsatility_map, filtered_traces


def compute_activity_mask(pulsatility_map):
    p_flat = pulsatility_map.ravel()

    if np.ptp(p_flat) < 1e-10:
        thresh = np.percentile(p_flat, 65)
        return pulsatility_map > thresh

    try:
        thresh = threshold_otsu(pulsatility_map)
        mask = pulsatility_map > thresh
        frac = np.mean(mask)
        if frac < 0.03 or frac > 0.85:
            thresh = np.percentile(p_flat, 65)
            mask = pulsatility_map > thresh
    except Exception:
        thresh = np.percentile(p_flat, 65)
        mask = pulsatility_map > thresh

    return mask


def compute_reference_trace(corrected_signals, activity_mask):
    mask_flat = activity_mask.flatten()
    active = corrected_signals[mask_flat]
    if len(active) == 0:
        return np.mean(corrected_signals, axis=0)
    return np.mean(active, axis=0)
