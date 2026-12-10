"""Audio perturbations used to stress-test ASR models.

Every function takes a mono float32 waveform at 16 kHz and returns a new
waveform at 16 kHz, so all conditions go through the same model input path.
All randomness is seeded, so every run produces the same perturbed audio.
"""
import numpy as np
from scipy import signal

SR = 16000


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def _mix_at_snr(clean, noise, snr_db):
    """Scale `noise` so that clean/noise power ratio equals snr_db, then add."""
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    noise = noise[: len(clean)]
    target_noise_rms = _rms(clean) / (10 ** (snr_db / 20))
    noise = noise * (target_noise_rms / _rms(noise))
    out = clean + noise
    peak = np.max(np.abs(out))
    return (out / peak * 0.99 if peak > 1 else out).astype(np.float32)


def white_noise(x, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    return _mix_at_snr(x, rng.standard_normal(len(x)).astype(np.float32), snr_db)


def babble_noise(x, others, snr_db, n_speakers=4, seed=0):
    """Overlap several *other* utterances to simulate a crowded room."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(others), size=min(n_speakers, len(others)), replace=False)
    babble = np.zeros(len(x), dtype=np.float32)
    for i in picks:
        o = others[i]
        o = np.tile(o, int(np.ceil(len(x) / len(o))))[: len(x)]
        babble += o / _rms(o)
    return _mix_at_snr(x, babble, snr_db)


def telephone(x):
    """Narrowband phone channel: 300-3400 Hz band-pass, 8 kHz round trip, 8-bit mu-law."""
    sos = signal.butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, x)
    y = signal.resample_poly(y, 1, 2)              # 16 kHz -> 8 kHz
    mu = 255.0
    y = np.clip(y / (np.max(np.abs(y)) + 1e-9), -1, 1)
    enc = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    enc = np.round((enc + 1) / 2 * mu) / mu * 2 - 1  # 8-bit quantisation
    y = np.sign(enc) * (np.expm1(np.abs(enc) * np.log1p(mu)) / mu)
    y = signal.resample_poly(y, 2, 1)              # back to 16 kHz for the model
    return (y * 0.9).astype(np.float32)


def reverb(x, rt60=0.6, seed=0):
    """Synthetic room reverb: exponentially decaying noise impulse response."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    y = signal.fftconvolve(x, ir)[: len(x)]
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)


def speed(x, factor):
    """Faster/slower speech (pitch shifts too, like a sped-up voice note)."""
    up, down = int(round(100 / factor)), 100
    return signal.resample_poly(x, up, down).astype(np.float32)


def build_conditions(others):
    """Name -> function(x, idx). `others` is a pool of utterances for babble."""
    return {
        "clean": lambda x, i: x,
        "white_20db": lambda x, i: white_noise(x, 20, seed=i),
        "white_10db": lambda x, i: white_noise(x, 10, seed=i),
        "white_0db": lambda x, i: white_noise(x, 0, seed=i),
        "babble_5db": lambda x, i: babble_noise(x, others, 5, seed=i),
        "telephone_8k": lambda x, i: telephone(x),
        "reverb_0.6s": lambda x, i: reverb(x, 0.6, seed=i),
        "speed_1.25x": lambda x, i: speed(x, 1.25),
    }
