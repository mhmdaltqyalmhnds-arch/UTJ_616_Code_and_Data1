#!/usr/bin/env python3
"""
Pure-NumPy WFDB Format-212 reader for PhysioNet MIT-BIH Noise Stress Test Database
(em, ma, bw; 360 Hz, 2 channels, 200 ADU/mV, 12-bit packed).
Resamples to 500 Hz via polyphase filtering (scipy.signal.resample_poly).
"""
from pathlib import Path
import numpy as np
from scipy import signal


def read_wfdb_212(record_base: Path, target_fs: int = 500) -> np.ndarray:
    """Return 2-channel array in Volts resampled to target_fs."""
    hea_path = Path(str(record_base) + ".hea")
    dat_path = Path(str(record_base) + ".dat")
    lines = [ln.strip() for ln in hea_path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    header_parts = lines[0].split()
    n_sig = int(header_parts[1])
    fs_orig = int(float(header_parts[2]))
    n_samp = int(header_parts[3])

    gains = []
    baselines = []
    for ch in range(n_sig):
        parts = lines[1 + ch].split()
        gain_str = parts[2].split("/")[0].split("(")[0]
        gain_val = float(gain_str) if gain_str else 200.0
        gains.append(200.0 if gain_val == 0.0 else gain_val)
        if "(" in parts[2]:
            baselines.append(float(parts[2].split("(")[1].split(")")[0]))
        else:
            baselines.append(float(parts[4]) if len(parts) > 4 else 1024.0)

    raw = np.fromfile(dat_path, dtype=np.uint8)
    # Format 212 packs 2 samples into 3 bytes
    n_triplets = len(raw) // 3
    b0 = raw[0 : n_triplets * 3 : 3].astype(np.int32)
    b1 = raw[1 : n_triplets * 3 : 3].astype(np.int32)
    b2 = raw[2 : n_triplets * 3 : 3].astype(np.int32)

    s0 = b0 + ((b1 & 0x0F) << 8)
    s1 = b2 + ((b1 & 0xF0) << 4)
    # 12-bit two's complement
    s0 = np.where(s0 >= 2048, s0 - 4096, s0)
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)

    sig = np.vstack([s0[:n_samp], s1[:n_samp]]).astype(np.float64)
    for ch in range(n_sig):
        # Convert ADU to Volts (gains are in ADU/mV)
        sig[ch] = ((sig[ch] - baselines[ch]) / gains[ch]) * 1e-3

    # Remove DC offset
    sig -= np.mean(sig, axis=1, keepdims=True)

    # Resample 360 Hz -> 500 Hz (25 / 18)
    if target_fs != fs_orig:
        from math import gcd
        g = gcd(target_fs, fs_orig)
        sig = signal.resample_poly(sig, target_fs // g, fs_orig // g, axis=1)
    return sig


def load_nstdb_all(nstdb_dir: Path, target_fs: int = 500) -> dict:
    """Load em, ma, bw records as unit-RMS-normalized templates + original RMS in Volts."""
    out = {}
    for name in ["em", "ma", "bw"]:
        arr = read_wfdb_212(nstdb_dir / name, target_fs=target_fs)
        # Use channel 0 (and channel 1 as alternate)
        rms = np.std(arr[0])
        out[name] = arr[0] / (rms + 1e-12)
        out[f"{name}_rms_V"] = rms
    return out


if __name__ == "__main__":
    d = load_nstdb_all(Path(__file__).parent / "data" / "nstdb")
    for k in ["em", "ma", "bw"]:
        print(f"NSTDB {k}: shape={d[k].shape}, orig_rms={d[k+'_rms_V']*1e3:.3f} mV")
