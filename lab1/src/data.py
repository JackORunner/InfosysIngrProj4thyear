"""Завантаження Google Speech Commands і перетворення аудіо в лог-Mel-спектрограми."""
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torchaudio.datasets import SPEECHCOMMANDS

SAMPLE_RATE = 16000
N_SAMPLES = SAMPLE_RATE  # 1 с
N_MELS = 40
N_FFT = 480              # вікно 30 мс
HOP = 160                # крок 10 мс -> 101 кадр
DEFAULT_CLASSES = ["yes", "no", "up", "down"]

_mel = torchaudio.transforms.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT,
                                            hop_length=HOP, n_mels=N_MELS)


def fix_length(wave: torch.Tensor) -> torch.Tensor:
    """Доповнює нулями або обрізає сигнал до 1 с (16000 семплів)."""
    if wave.shape[-1] < N_SAMPLES:
        wave = torch.nn.functional.pad(wave, (0, N_SAMPLES - wave.shape[-1]))
    return wave[..., :N_SAMPLES]


def features(wave: torch.Tensor) -> torch.Tensor:
    """Сигнал [N] -> лог-Mel-спектрограма [1, N_MELS, 101] (вхід CNN)."""
    spec = _mel(fix_length(wave))
    return torch.log(spec + 1e-6).unsqueeze(0)


def load_wav(source, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Читає WAV (шлях або file-like), робить моно і 16 кГц."""
    data, sr = sf.read(source, dtype="float32", always_2d=True)
    wave = torch.from_numpy(data.mean(axis=1))
    if sr != target_sr:
        wave = torchaudio.functional.resample(wave, sr, target_sr)
    return wave


def split_files(root: str, subset: str, classes, download: bool = True):
    """Файли офіційного поділу датасету (validation_list.txt / testing_list.txt) для потрібних класів."""
    Path(root).mkdir(parents=True, exist_ok=True)
    ds = SPEECHCOMMANDS(root, download=download, subset=subset)
    files = [Path(p) for p in ds._walker]
    return [(p, classes.index(p.parent.name)) for p in files if p.parent.name in classes]


def load_split(root: str, subset: str, classes, max_per_class: int = 0, seed: int = 42):
    """Тензори X [N, 1, 40, 101] і y [N] для вибірки training / validation / testing."""
    items = split_files(root, subset, classes)
    if max_per_class:
        rnd = random.Random(seed)
        rnd.shuffle(items)
        per, kept = {}, []
        for path, label in items:
            if per.get(label, 0) < max_per_class:
                per[label] = per.get(label, 0) + 1
                kept.append((path, label))
        items = sorted(kept)
    xs = [features(load_wav(str(p))) for p, _ in items]
    x = torch.stack(xs) if xs else torch.empty(0, 1, N_MELS, 101)
    y = torch.tensor([label for _, label in items], dtype=torch.long)
    return x, y, [str(p) for p, _ in items]


def normalize_stats(x: torch.Tensor):
    return float(x.mean()), float(x.std())


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
