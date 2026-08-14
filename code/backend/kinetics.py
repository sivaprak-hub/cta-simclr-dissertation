import numpy as np
from scipy.signal import find_peaks


def detect_beats(reference_trace, time_stamps, fps_eff):
    sig_range = np.max(reference_trace) - np.min(reference_trace)
    if sig_range < 1e-6:
        return np.array([], dtype=int)

    min_dist = max(int(fps_eff * 0.8), 2)
    peaks, _ = find_peaks(
        reference_trace,
        prominence=sig_range * 0.15,
        distance=min_dist,
    )
    return peaks


def get_time_at_level(time, signal, start_idx, end_idx, level, mode='rising'):
    if start_idx >= end_idx:
        return np.nan
    segment = signal[start_idx:end_idx]
    t_segment = time[start_idx:end_idx]
    try:
        if mode == 'rising':
            matches = np.where(segment >= level)[0]
        else:
            matches = np.where(segment <= level)[0]

        if len(matches) == 0:
            return np.nan

        i = matches[0]
        if i == 0:
            return t_segment[0]

        y1, y2 = segment[i - 1], segment[i]
        t1, t2 = t_segment[i - 1], t_segment[i]
        if y2 == y1:
            return t1
        return t1 + (level - y1) / (y2 - y1) * (t2 - t1)
    except Exception:
        return np.nan


def extract_detailed_features(time_stamps, signal):
    sig_range = np.max(signal) - np.min(signal)
    if sig_range < 1e-6:
        return None

    max_peaks, props = find_peaks(signal, prominence=sig_range * 0.15)
    if len(max_peaks) == 0:
        return None
    peak_idx = max_peaks[np.argmax(props['prominences'])]

    min_peaks, _ = find_peaks(-signal)
    pre = min_peaks[min_peaks < peak_idx]

    if len(pre) > 0:
        start_idx = pre[-1]
    else:
        sig_min = np.min(signal[:peak_idx + 1])
        rough_amp = signal[peak_idx] - sig_min
        thresh5 = sig_min + 0.05 * rough_amp
        below = np.where(signal[:peak_idx] <= thresh5)[0]
        start_idx = int(below[-1]) if len(below) > 0 else 0

    baseline = signal[start_idx]
    amp = signal[peak_idx] - baseline
    t_start = time_stamps[start_idx]
    peak_time = time_stamps[peak_idx]

    if len(max_peaks) >= 2:
        beat_period_frames = int(np.median(np.diff(max_peaks)))
    else:
        beat_period_frames = len(signal) // 2
    end_search = min(len(signal), peak_idx + int(beat_period_frames * 1.5))

    post = min_peaks[min_peaks > peak_idx]
    post_in_window = post[post < end_search]
    end_idx = int(post_in_window[0]) if len(post_in_window) > 0 else end_search

    levs = [baseline + x * amp for x in [0.1, 0.5, 0.9]]

    t_on = [get_time_at_level(time_stamps, signal, start_idx, peak_idx + 1, l, 'rising')
            for l in levs]
    t_off = [get_time_at_level(time_stamps, signal, peak_idx, end_search, l, 'decay')
             for l in reversed(levs)]

    def dms(t1, t2):
        return abs(t1 - t2) * 1000 if not np.isnan(t1) and not np.isnan(t2) else np.nan

    # T_OFF_ms = time from peak to the point where the signal returns to baseline.
    t_return = get_time_at_level(time_stamps, signal, peak_idx, end_search,
                                  baseline + 0.02 * amp, 'decay')
    T_OFF_ms = dms(t_return, peak_time)
    if np.isnan(T_OFF_ms) and end_idx < len(time_stamps):
        T_OFF_ms = dms(time_stamps[end_idx], peak_time)

    # CD = T_ON + T_OFF  (onset → peak → baseline return, per Ca²⁺ transient diagram)
    T_ON_ms_val = (peak_time - t_start) * 1000
    cd = T_ON_ms_val + T_OFF_ms if not np.isnan(T_OFF_ms) else np.nan
    cd_estimated = np.isnan(cd)

    return {
        'BPM':      (len(max_peaks) / (time_stamps[-1] - time_stamps[0])) * 60
                    if (time_stamps[-1] - time_stamps[0]) > 0 else 0,
        'Amp':      amp,
        'F0':       baseline,
        'T_ON_ms':  (peak_time - t_start) * 1000,
        'T10_ON':   dms(t_on[0],  t_start),
        'T50_ON':   dms(t_on[1],  t_start),
        'T90_ON':   dms(t_on[2],  t_start),
        'T10_OFF':  dms(t_off[0], peak_time),
        'T50_OFF':  dms(t_off[1], peak_time),
        'T90_OFF':  dms(t_off[2], peak_time),
        'CD':       cd,
        'CD_estimated': cd_estimated,
        'T_OFF_ms': T_OFF_ms,
    }


def _fit_decay_tau(signal, time_stamps, peak_idx, end_idx, baseline, amp):
    d_sig = signal[peak_idx: end_idx]
    d_time = time_stamps[peak_idx: end_idx] - time_stamps[peak_idx]
    if len(d_sig) < 5 or amp < 1e-9:
        return np.nan
    y_norm = (d_sig - baseline) / amp
    valid = (y_norm > 0.05) & (y_norm < 0.95)
    if np.sum(valid) < 4:
        return np.nan
    try:
        slope, _ = np.polyfit(d_time[valid], np.log(np.clip(y_norm[valid], 1e-10, None)), 1)
        if slope >= 0:
            return np.nan
        return (-1.0 / slope) * 1000
    except Exception:
        return np.nan


def extract_beat_averaged_features(time_stamps, signal, beat_peaks, raw_signal=None):
    if beat_peaks is None or len(beat_peaks) == 0:
        return extract_detailed_features(time_stamps, signal)

    sig_range = np.max(signal) - np.min(signal)
    if sig_range < 1e-6:
        return None

    def dms(t1, t2):
        return abs(t1 - t2) * 1000 if not (np.isnan(t1) or np.isnan(t2)) else np.nan

    if len(beat_peaks) >= 2:
        med_period = int(np.median(np.diff(beat_peaks)))
    else:
        med_period = len(signal) // 2
    half_period = max(med_period // 2, 3)

    per_beat = []
    for peak_idx in beat_peaks:
        peak_idx = int(peak_idx)
        if peak_idx >= len(signal):
            continue

        lookback = max(0, peak_idx - half_period)
        pre_seg = signal[lookback: peak_idx]
        if len(pre_seg) == 0:
            continue
        start_rel = int(np.argmin(pre_seg))
        start_idx = lookback + start_rel

        baseline = signal[start_idx]
        amp = signal[peak_idx] - baseline
        if amp <= 0 or amp < sig_range * 0.02:
            continue

        # F0 is the absolute diastolic fluorescence — must come from the raw
        # (pre-correction) signal; the corrected signal sits at ~0 at diastole.
        F0 = raw_signal[start_idx] if raw_signal is not None else baseline

        t_start = time_stamps[start_idx]
        peak_time = time_stamps[peak_idx]

        # end_search: 1.5× period — generous window for threshold crossings.
        # end_tau:    clipped to the first per-cell valley after the peak so
        #             the exponential fit doesn't include the next upstroke.
        end_search = min(len(signal), peak_idx + int(med_period * 1.5))
        post_seg = signal[peak_idx: end_search]
        post_vs, _ = find_peaks(-post_seg, distance=max(3, med_period // 4))
        if len(post_vs) > 0:
            end_tau = peak_idx + int(post_vs[0]) + 1
        else:
            end_tau = min(len(signal), peak_idx + med_period)

        levs_rise = [baseline + f * amp for f in (0.1, 0.5, 0.9)]
        t10_on_t, t50_on_t, t90_on_t = [
            get_time_at_level(time_stamps, signal, start_idx, peak_idx + 1, lv, 'rising')
            for lv in levs_rise
        ]

        t10_off_t = get_time_at_level(time_stamps, signal, peak_idx, end_search,
                                       baseline + 0.9 * amp, 'decay')
        t50_off_t = get_time_at_level(time_stamps, signal, peak_idx, end_search,
                                       baseline + 0.5 * amp, 'decay')

        tau_ms = _fit_decay_tau(signal, time_stamps, peak_idx, end_tau, baseline, amp)

        if not np.isnan(tau_ms):
            T90_OFF = tau_ms * np.log(10)
            T_OFF_ms = tau_ms * np.log(20)
        else:
            t90_off_t = get_time_at_level(time_stamps, signal, peak_idx, end_search,
                                           baseline + 0.1 * amp, 'decay')
            T90_OFF = dms(t90_off_t, peak_time)
            t_off_5 = get_time_at_level(time_stamps, signal, peak_idx, end_search,
                                         baseline + 0.05 * amp, 'decay')
            T_OFF_ms = dms(t_off_5, peak_time)
            t50_ms = dms(t50_off_t, peak_time)
            if np.isnan(T90_OFF) and not np.isnan(t50_ms):
                T90_OFF = t50_ms * (np.log(10) / np.log(2))
            if np.isnan(T_OFF_ms) and not np.isnan(T90_OFF):
                T_OFF_ms = T90_OFF * (np.log(20) / np.log(10))

        per_beat.append({
            'Amp':      amp,
            'F0':       F0,
            'T_ON_ms':  (peak_time - t_start) * 1000,
            'T10_ON':   dms(t10_on_t, t_start),
            'T50_ON':   dms(t50_on_t, t_start),
            'T90_ON':   dms(t90_on_t, t_start),
            'T10_OFF':  dms(t10_off_t, peak_time),
            'T50_OFF':  dms(t50_off_t, peak_time),
            'T90_OFF':  T90_OFF,
            'T_OFF_ms': T_OFF_ms,
        })

    if not per_beat:
        return extract_detailed_features(time_stamps, signal)

    keys = ['Amp', 'F0', 'T_ON_ms', 'T10_ON', 'T50_ON', 'T90_ON',
            'T10_OFF', 'T50_OFF', 'T90_OFF', 'T_OFF_ms']
    result = {}
    for k in keys:
        vals = [b[k] for b in per_beat if not np.isnan(b[k])]
        result[k] = float(np.mean(vals)) if vals else np.nan

    total_dur = time_stamps[-1] - time_stamps[0]
    result['BPM'] = (len(per_beat) / total_dur) * 60 if total_dur > 0 else 0.0

    t_on = result.get('T_ON_ms', np.nan)
    t_off = result.get('T_OFF_ms', np.nan)
    # CD = T_ON + T_OFF  (onset → peak → baseline return, per Ca²⁺ transient diagram)
    if not np.isnan(t_on) and not np.isnan(t_off):
        result['CD'] = t_on + t_off
    else:
        result['CD'] = np.nan

    return result


def calculate_synchronicity(signals):
    if signals.shape[0] < 2:
        return 0.0
    corr = np.corrcoef(signals)
    n = corr.shape[0]
    off_diag = corr[np.triu_indices(n, k=1)]
    return float(np.clip(np.nanmean(off_diag), 0.0, 1.0)) if len(off_diag) > 0 else 0.0
