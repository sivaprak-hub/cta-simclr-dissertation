import json
import os
import re
import struct
import xml.etree.ElementTree as ET
import numpy as np
import tifffile

try:
    from aicsimageio import AICSImage
except Exception:
    AICSImage = None


def _find_ets_files(vsi_path):
    base = os.path.splitext(os.path.basename(vsi_path))[0]
    companion = os.path.join(os.path.dirname(vsi_path), f'_{base}_')
    if not os.path.isdir(companion):
        return []
    results = []
    for root, _dirs, files in os.walk(companion):
        for f in files:
            if f.lower().endswith('.ets'):
                results.append(os.path.join(root, f))
    return sorted(results)


def _read_ets(ets_path):
    """Read all frames from an Olympus ETS file.

    Binary layout:
      0-63   SIS outer header  — dir_offset at [32], dir_count at [40]
      64-127 ETS sub-header    — width at [92], height at [96]
      EOF-N  tile directory    — dir_count x 44-byte entries

    Each 44-byte entry: struct '<11I'
      (type, pad, pad, T_idx, pad, pad, pad, offset_lo, offset_hi, size, seq)
    """
    file_size = os.path.getsize(ets_path)
    with open(ets_path, 'rb') as fh:
        hdr = fh.read(128)

    if hdr[:3] != b'SIS':
        raise ValueError(f"Not a valid ETS file (bad magic): {ets_path}")

    dir_offset = struct.unpack_from('<Q', hdr, 32)[0]
    dir_count = struct.unpack_from('<Q', hdr, 40)[0]
    width = struct.unpack_from('<I', hdr, 92)[0]
    height = struct.unpack_from('<I', hdr, 96)[0]

    with open(ets_path, 'rb') as fh:
        fh.seek(dir_offset)
        raw_dir = fh.read(file_size - dir_offset)

    entries = []
    for i in range(int(dir_count)):
        e = struct.unpack_from('<11I', raw_dir, i * 44)
        t_idx = e[3]
        offset = e[7] | (e[8] << 32)
        size = e[9]
        entries.append((t_idx, offset, size))

    if not entries:
        raise ValueError(f"ETS file contains no tile entries: {ets_path}")

    frame_pixels = width * height
    sample_size = entries[0][2]
    if sample_size == frame_pixels:
        dtype = np.uint8
    elif sample_size == frame_pixels * 2:
        dtype = np.uint16
    else:
        dtype = np.uint8

    entries_sorted = sorted(entries, key=lambda e: e[0])
    n_frames = len(entries_sorted)

    result = np.empty((n_frames, height, width), dtype=dtype)
    with open(ets_path, 'rb') as fh:
        for i, (_t, offset, size) in enumerate(entries_sorted):
            fh.seek(offset)
            result[i] = np.frombuffer(fh.read(size), dtype=dtype).reshape(height, width)

    return result


def load_image(path):
    if path.lower().endswith('.vsi'):
        ets_files = _find_ets_files(path)
        if ets_files:
            return _read_ets(max(ets_files, key=os.path.getsize))
        if AICSImage is None:
            raise ImportError("aicsimageio not installed. Run: pip install aicsimageio")
        return AICSImage(path).get_image_data("TYX")

    with tifffile.TiffFile(path) as tif:
        data = tif.asarray()
        axes = ''
        try:
            axes = tif.series[0].axes.upper()
        except Exception:
            pass

    if data.ndim == 2:
        return data[np.newaxis, ...]

    if data.ndim == 3:
        return data

    if data.ndim == 4:
        if axes and 'C' in axes:
            data = np.take(data, 0, axis=axes.index('C'))
        elif axes and 'T' in axes and 'Z' in axes:
            data = np.take(data, 0, axis=axes.index('Z'))
        elif axes and len(axes) == 4:
            try:
                t_pos = axes.index('T')
                y_pos = axes.index('Y')
                x_pos = axes.index('X')
                other = [i for i in range(4) if i not in (t_pos, y_pos, x_pos)][0]
                data = np.take(data, 0, axis=other)
            except Exception:
                data = data[0]
        else:
            small_ax = int(np.argmin(data.shape))
            data = np.take(data, 0, axis=small_ax) if data.shape[small_ax] <= 4 else data[0]
        return data if data.ndim == 3 else data[0]

    raise ValueError(f"Unsupported TIFF shape {data.shape}.")


def read_file_timing(path):
    """Extract FPS from file metadata. Returns dict with fps, T, source keys."""
    result = {'fps': None, 'T': None, 'source': None}

    sidecar = os.path.splitext(path)[0] + '.fps'
    if os.path.isfile(sidecar):
        try:
            with open(sidecar) as fh:
                data = json.load(fh)
            fps_val = float(data.get('fps', 0))
            if fps_val > 0:
                result['fps'] = fps_val
                result['source'] = f"sidecar ({sidecar})"
                return result
        except Exception:
            pass

    if path.lower().endswith('.vsi'):
        try:
            ets_files = _find_ets_files(path)
            if ets_files:
                with open(max(ets_files, key=os.path.getsize), 'rb') as fh:
                    hdr = fh.read(48)
                result['T'] = int(struct.unpack_from('<Q', hdr, 40)[0])
        except Exception:
            pass
        return result

    if not path.lower().endswith(('.tif', '.tiff')):
        return result

    try:
        with tifffile.TiffFile(path) as tif:
            try:
                result['T'] = int(tif.series[0].shape[0])
            except Exception:
                pass

            ij = tif.imagej_metadata or {}
            software_tag = tif.pages[0].tags.get(305)
            written_by_tifffile = software_tag and 'tifffile' in str(software_tag.value).lower()

            fi = ij.get('finterval')
            if fi and float(fi) > 0:
                fi_f = float(fi)
                if not (fi_f == 1.0 and written_by_tifffile):
                    result['fps'] = round(1.0 / fi_f, 4)
                    result['source'] = 'ImageJ metadata (finterval)'
                    return result

            fp = ij.get('fps')
            if fp and float(fp) > 0:
                result['fps'] = round(float(fp), 4)
                result['source'] = 'ImageJ metadata (fps)'
                return result

            if tif.is_ome:
                try:
                    root = ET.fromstring(tif.ome_metadata)
                    for pixels in root.iter():
                        if pixels.tag.endswith('Pixels'):
                            ti = pixels.get('TimeIncrement')
                            tu = pixels.get('TimeIncrementUnit', 's')
                            if ti:
                                ti = float(ti)
                                if tu in ('ms', 'millisecond', 'Milliseconds'):
                                    ti /= 1000.0
                                elif tu in ('min', 'Minutes'):
                                    ti *= 60.0
                                if ti > 0:
                                    result['fps'] = round(1.0 / ti, 4)
                                    result['source'] = 'OME-TIFF (TimeIncrement)'
                                    return result
                except Exception:
                    pass

            mm = getattr(tif, 'micromanager_metadata', None)
            if mm:
                try:
                    interval_ms = mm.get('Summary', {}).get('Interval_ms')
                    if interval_ms and float(interval_ms) > 0:
                        result['fps'] = round(1000.0 / float(interval_ms), 4)
                        result['source'] = 'MicroManager (Interval_ms)'
                        return result
                except Exception:
                    pass

            info_str = ij.get('Info', '')
            if info_str:
                try:
                    vals = {int(m.group(1)): float(m.group(2))
                            for m in re.finditer(r'^Value #(\d+)\s*=\s*([\d.eE+\-]+)',
                                                 info_str, re.MULTILINE)}
                    units = {int(m.group(1)): m.group(2).strip()
                             for m in re.finditer(r'^Units #(\d+)\s*=\s*([^\n]+)',
                                                  info_str, re.MULTILINE)}
                    ts_ms = [vals[i] for i in sorted(vals) if '10^-3s^1' in units.get(i, '')]
                    if len(ts_ms) >= 2:
                        ts = np.array(ts_ms) / 1000.0
                        avg_interval = (ts[-1] - ts[0]) / (len(ts) - 1)
                        if avg_interval > 0:
                            result['fps'] = round(1.0 / avg_interval, 4)
                            result['source'] = 'Olympus cellSens (frame timestamps)'
                            result['timestamps'] = ts
                            return result
                except Exception:
                    pass
    except Exception:
        pass

    return result


def save_fps_sidecar(tiff_path, fps):
    sidecar = os.path.splitext(tiff_path)[0] + '.fps'
    with open(sidecar, 'w') as fh:
        json.dump({'fps': fps, 'path': os.path.basename(tiff_path)}, fh)


def convert_single_vsi(input_path):
    """Convert a VSI file to ImageJ TIFF. FPS is not embedded — Olympus VSI has no frame rate metadata."""
    try:
        ets_files = _find_ets_files(input_path)
        if ets_files:
            data = _read_ets(max(ets_files, key=os.path.getsize))
        elif AICSImage is not None:
            img = AICSImage(input_path)
            if "C" in img.dims.order:
                data = img.get_image_data("TCYX")[:, 0, :, :]
            else:
                data = img.get_image_data("TYX")
        else:
            return False, "No ETS companion file found and aicsimageio is not installed."

        save_path = os.path.splitext(input_path)[0] + ".tif"
        tifffile.imwrite(save_path, data, photometric='minisblack',
                         metadata={'axes': 'TYX'}, imagej=True)
        return True, f"Saved {data.shape[0]} frames to {os.path.basename(save_path)}"
    except Exception as e:
        return False, str(e)
