"""Hit sounds: onset detection on the video's audio track."""
from __future__ import annotations

import subprocess

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

SPEED_OF_SOUND = 343.0


def load_audio(video_path: str, sr: int = 48000) -> np.ndarray | None:
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr),
           "-f", "f32le", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None
    return np.frombuffer(res.stdout, np.float32).astype(np.float64)


def onsets(x: np.ndarray, sr: int = 48000, band=(800, 6000), min_sep_s=0.1, k_mad=30.0):
    """Impulsive onsets (racket / bounce 'pock'). Returns (times_s, strengths).

    Band-pass, rectify, 2 ms moving-average envelope; peaks above median + k*MAD of the
    envelope (robust to steady wind/traffic noise). The reported time is the steepest
    rise in the 6 ms before the peak, within ~1 ms of the impact for a sharp transient.
    Strength is in MAD units (bounces are usually much weaker than hits).
    """
    if x is None or len(x) < sr // 10:
        return np.array([]), np.array([])
    sos = butter(4, band, btype="band", fs=sr, output="sos")
    y = np.abs(sosfiltfilt(sos, x))
    win = max(int(0.002 * sr), 1)
    env = np.convolve(y, np.ones(win) / win, mode="same")
    med = np.median(env)
    mad = np.median(np.abs(env - med)) + 1e-12
    pk, props = find_peaks(env, height=med + k_mad * mad, distance=int(min_sep_s * sr))
    d = np.diff(env, prepend=env[0])
    times = []
    for p in pk:
        a = max(p - int(0.006 * sr), 0)
        times.append((a + int(np.argmax(d[a:p + 1]))) / sr)
    return np.array(times), (props["peak_heights"] - med) / mad
