import numpy as np
import librosa

from events import SR

N_MELS, N_FFT, HOP = 64, 1024, 256
EDGE_FRAMES = int(0.5 * SR / HOP)   # 0.5 s


def event_spectrogram(audio):
    spec = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    db = librosa.power_to_db(spec, ref=np.max)
    return np.clip((db + 80.0) / 80.0, 0, 1).astype(np.float32)


def features_from_event(audio):
    S = event_spectrogram(audio)
    flux = np.abs(np.diff(S, axis=1)).mean(axis=1) if S.shape[1] > 1 else np.zeros(N_MELS, np.float32)
    return np.concatenate([
        S.mean(axis=1), S.std(axis=1),
        S[:, :EDGE_FRAMES].mean(axis=1), S[:, -EDGE_FRAMES:].mean(axis=1),
        flux,
    ]).astype(np.float32)


# ---- augmentation (training copies only)

def trim_jitter(audio, rng):
    start, end = int(rng.uniform(0, 0.08) * SR), len(audio) - int(rng.uniform(0, 0.12) * SR)
    return audio[start:end] if end - start > SR // 2 else audio


def mix_noise(audio, noise, rng, snr_db=(5, 20)):
    n = noise[rng.integers(len(noise))]
    if len(n) < len(audio):
        n = np.tile(n, len(audio) // len(n) + 1)
    off = rng.integers(len(n) - len(audio) + 1)
    n = n[off:off + len(audio)]
    gain = (np.sqrt(np.mean(audio ** 2)) + 1e-9) / (np.sqrt(np.mean(n ** 2)) + 1e-9) * 10 ** (-rng.uniform(*snr_db) / 20)
    return (audio + gain * n).astype(np.float32)


def augmented_copies(audio, n, rng, noise=()):
    out = []
    for _ in range(n):
        y = trim_jitter(audio, rng)
        if len(noise) and rng.random() < 0.5:
            y = mix_noise(y, noise, rng)
        out.append(y)
    return out
