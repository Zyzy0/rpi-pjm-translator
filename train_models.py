#!/usr/bin/env python3
"""Przygotowanie danych i trening ASL (Python 3.10+).
Pakiety: torch torchvision numpy pillow opencv-python mediapipe kagglehub matplotlib.
Uruchom w katalogu projektu. Pomoc dla polecenia uzyskasz przez -h lub --help.

python train_models_v2.py prepare --include-synthetic
python train_models_v2.py one --model resnet18_plain
python train_models_v2.py group --group mediapipe --size 224
python train_models_v2.py all --include-synthetic

prepare tworzy podział, szkielety i współrzędne bez treningu.
one --model ID, group --group raw|mediapipe|coordinates i all przygotowują
potrzebne dane automatycznie. Modele są trenowane kolejno.
--data-root DIR  domyślnie data, lokalne zdjęcia w raw/<slug>/<klasa>/
--include-synthetic  dodaj tylko rendery z <litera>/lit/ (także Lit lub LIT).
    Litery a–z są mapowane na A–Z. Pomijamy maski segmentation i pliki annotation.
--no-download  użyj tylko dostępnych lokalnych zbiorów i lokalnego modelu dłoni
--landmarker-model PLIK  własny plik .task zamiast lokalnego lub pobieranego
--reprocess-mediapipe  przelicz detekcje oraz wymagane obrazy
--size 320|224  bok obrazu RGB, domyślnie 320
--seed 42  ziarno podziału i treningu
--output-dir DIR  katalog eksperymentów, domyślnie runs_v2
    Identyczne zdjęcia z różnymi etykietami są pomijane przed podziałem.
    Wszystkie ich kopie trafiają do raportu label_conflicts_*.csv w tym katalogu.

--check  sprawdź zależności, dane, urządzenie i wybrane architektury bez treningu.
    Może pobrać zbiory i model dłoni. Nie przetwarza całego zbioru MediaPipe.
Błędy przygotowania trafiają do --output-dir/errors.log, błędy treningu
do errors.log w podkatalogu eksperymentu.

Opcje treningu
--resume  wznów od końca ostatniej pełnej epoki, pomijając gotowe modele.
--skip-completed  pomiń gotowe modele. Niedokończone zacznij od początku
    po zachowaniu kopii poprzedniego katalogu, chyba że podano też --resume.
--run-dir DIR  wskaż konkretny katalog poprzedniego uruchomienia z config.json.
    Bez tej opcji wyszukiwany jest ostatni zgodny eksperyment w --output-dir.
    Przy wznowieniu powtórz opcje treningu i wybór danych.
python train_models_v2.py all --include-synthetic --check
python train_models_v2.py all --include-synthetic --resume --skip-completed

--models-root DIR  domyślnie models. Opcjonalny <ID>/model_spec.py zastępuje
    model wbudowany. Wymaga SPEC i build_model(num_classes, input_shape).
    Wejście ma kształt (3,H,W) lub (63,), wyjściem są logity.
--epochs 100  limit epok
--patience 10  liczba epok bez spadku straty walidacyjnej
--batch-size 32  liczba próbek na krok
--learning-rate 0.0001  początkowy krok optymalizatora
--weight-decay 0.0001  regularyzacja AdamW
--workers 0  procesy DataLoadera
--horizontal-flip  opcjonalne odbicie podczas treningu obrazowego

Rozdział 3 określa reprezentacje i reguły oceny. Parametry uczenia pochodzą
z projektu. Podział źródeł poprzedza detekcję. N = M + K, gdzie K to NO HAND.
Po treningu każdego modelu najlepsze wagi są oceniane na części testowej (15%).
W katalogu modelu automatycznie powstają dwie macierze (CSV i PNG).
test_classifier pokazuje top-1 przed progiem dla próbek przekazanych do sieci.
test_pipeline obejmuje cały test, w tym UNKNOWN poniżej 0.80 i NO HAND.
Wiersze oznaczają klasy rzeczywiste, kolumny wyniki. Kolor pokazuje udział
w wierszu, liczby oznaczają liczbę próbek.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
import urllib.request
import traceback
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_SIZE = 320
SPLIT_RATIOS = (0.70, 0.15, 0.15)
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_ORDER = [*(chr(i) for i in range(ord("A"), ord("Z") + 1)), "del", "nothing", "space"]
MODEL_GROUPS: dict[str, tuple[str, ...]] = {
    "raw": ("squeezenet_plain", "resnet18_plain", "simple_cnn_plain", "mobilenet_v2_plain"),
    "mediapipe": ("squeezenet_mediapipe", "resnet18_mediapipe", "simple_cnn_mediapipe", "mobilenet_v2_mediapipe"),
    "coordinates": ("gru_landmarks", "lstm_landmarks"),
}
MODEL_IDS = tuple(model_id for ids in MODEL_GROUPS.values() for model_id in ids)
DATASETS = {
    "asl-alphabet": {
        "kaggle": "grassknoted/asl-alphabet",
        "candidates": ("asl_alphabet_train/asl_alphabet_train", "asl_alphabet_train"),
    },
    "aslamerican-sign-language-aplhabet-dataset": {
        "kaggle": "debashishsau/aslamerican-sign-language-aplhabet-dataset",
        "candidates": ("ASL_Alphabet_Dataset/asl_alphabet_train", "asl_alphabet_train"),
    },
    "asl-alphabet-synthetic": {
        "kaggle": "allexmendes/asl-alphabet-synthetic",
        "candidates": ("Train_Alphabet", "train", "Train", ""),
    },
}
SYNTHETIC_DATASET = "asl-alphabet-synthetic"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]




THRESHOLD = 0.80
PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    source: str


def canonical_class(name: str, key: str) -> str:
    if key == SYNTHETIC_DATASET:
        letter = name.strip()
        if len(letter) == 1 and letter.isascii() and letter.isalpha():
            return letter.upper()
        return ""
    if name.strip().lower() in {"blank", "none", "no_sign"}:
        return "nothing"
    return name.strip()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def kaggle_download(dataset_key: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Brak kagglehub. Zainstaluj go albo umieść dane w --data-root.") from exc
    print(f"[data] Pobieram {DATASETS[dataset_key]['kaggle']} przez KaggleHub...")
    return Path(kagglehub.dataset_download(DATASETS[dataset_key]["kaggle"]))


def get_hand_landmarker_path(data_root: Path, requested_path: Path | None) -> Path:
    """Użyj wskazanego task modelu lub pobierz oficjalny model MediaPipe do data/models."""
    if requested_path is not None:
        model_path = requested_path.expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono modelu MediaPipe: {model_path}")
        return model_path
    model_path = data_root / "models" / "hand_landmarker.task"
    if model_path.is_file():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(".task.tmp")
    print(f"[mediapipe] Pobieram model Hand Landmarker do {model_path}")
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, temporary_path)
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return model_path



def image_root(location, key):
    """Preferuj część treningową archiwum. Odrzuć niejednoznaczne katalogi."""
    def labeled(folder):
        return folder.is_dir() and sum(
            p.is_dir() and canonical_class(p.name, key) in CLASS_ORDER for p in folder.iterdir()
        ) >= 2

    for suffix in (*DATASETS[key]["candidates"], ""):
        if labeled(location / suffix):
            return location / suffix
    matches = []
    for folder, dirs, _ in os.walk(location):
        dirs[:] = [d for d in dirs if not d.startswith(".") and "test" not in d.lower()]
        if labeled(Path(folder)):
            matches.append(Path(folder))
            dirs.clear()
    if len(matches) != 1:
        raise ValueError(f"Wskaż katalog klas w data/raw/{key}. Znaleziono {matches}")
    return matches[0]


def originals(args):
    samples, hashes, seen = [], [], {}
    conflicts = set()
    for key in DATASETS:
        if key == SYNTHETIC_DATASET and not args.include_synthetic:
            continue
        location = args.data_root / "raw" / key
        if not location.exists():
            if args.no_download:
                if key == SYNTHETIC_DATASET:
                    raise FileNotFoundError(location)
                print(f"Pominięto niedostępne źródło {key}")
                continue
            location = kaggle_download(key)
        root = image_root(location, key)
        before = len(samples)
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            label = canonical_class(folder.name, key)
            image_dir = folder
            if key == SYNTHETIC_DATASET:
                if not label:
                    continue  # np. Resources obok katalogów liter
                renders = [d for d in folder.iterdir() if d.is_dir() and d.name.casefold() == "lit"]
                if len(renders) != 1:
                    raise ValueError(f"Oczekiwano jednego katalogu lit w {folder}, znaleziono {len(renders)}")
                image_dir = renders[0]
            class_start = len(samples)
            for path in sorted(image_dir.rglob("*")):
                if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                    continue
                if label not in CLASS_ORDER:
                    raise ValueError(f"Nieznana klasa w {path}")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if seen.setdefault(digest, label) != label:
                    conflicts.add(digest)
                hashes.append(digest)
                samples.append(Sample(path, CLASS_ORDER.index(label), key))
            if key == SYNTHETIC_DATASET and len(samples) == class_start:
                raise ValueError(f"Brak obrazów syntetycznych w {image_dir}")
        if before == len(samples):
            raise ValueError(f"Brak zdjęć w {root}")
        print(f"{key} — {len(samples)-before} zdjęć", flush=True)
    if not samples:
        raise ValueError("Brak lokalnych zdjęć. Sprawdź --data-root i --no-download.")
    if conflicts:
        # Dopiero po sprawdzeniu wszystkich źródeł znamy też wcześniejsze kopie.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = args.output_dir / f"label_conflicts_{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
        kept_samples, kept_hashes = [], []
        with report.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sha256", "source", "class", "path"])
            for sample, digest in zip(samples, hashes):
                if digest in conflicts:
                    writer.writerow([digest, sample.source, CLASS_ORDER[sample.label], sample.path])
                else:
                    kept_samples.append(sample)
                    kept_hashes.append(digest)
        print(f"[Dane] Sprzeczne etykiety: {len(conflicts)} grup. "
              f"Pominięto {len(samples) - len(kept_samples)} plików. "
              f"Pozostało {len(kept_samples)}. Raport: {report}", flush=True)
        if not kept_samples:
            raise ValueError(f"Wszystkie zdjęcia mają sprzeczne etykiety. Sprawdź {report}")
        return kept_samples, kept_hashes
    return samples, hashes


def split_samples(samples: list[Sample], hashes, seed: int) -> tuple[list[int], list[int], list[int]]:
    """Split stratyfikowany; identyczne pliki nie trafiają do różnych części."""
    groups_by_class: dict[int, dict[str, list[int]]] = {}
    for index, sample in enumerate(samples):
        groups_by_class.setdefault(sample.label, {}).setdefault(hashes[index], []).append(index)
    splits: list[list[int]] = [[], [], []]
    for label, groups in sorted(groups_by_class.items()):
        keys = sorted(groups)
        random.Random(seed + label).shuffle(keys)
        count = len(keys)
        train_count = max(1, int(count * SPLIT_RATIOS[0]))
        val_count = int(count * SPLIT_RATIOS[1])
        if count >= 3:
            val_count = max(1, val_count)
            if train_count + val_count >= count:
                train_count, val_count = count - 2, 1
        for position, key in enumerate(keys):
            part = 0 if position < train_count else (1 if position < train_count + val_count else 2)
            splits[part].extend(groups[key])
    for part in splits:
        part.sort()
    return tuple(splits)  # type: ignore[return-value]



def rgb(path, size):
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Nie można odczytać {path}")
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (size, size))


def draw(image, xyz):
    import cv2
    h, w = image.shape[:2]
    points = [tuple(map(int, point)) for point in
              np.clip(xyz[:, :2] * [w, h], 0, [w-1, h-1])]
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, points[a], points[b], (0, 255, 0), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 5, (255, 0, 0), -1, cv2.LINE_AA)
    return image


def validate_xyz(xyz, path):
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Oczekiwano 21 poprawnych trójek XYZ w {path}")
    return xyz.astype(np.float32, copy=False)


def detector_options(args):
    import cv2
    import mediapipe as mp
    task = args.landmarker_model
    if task is None:
        local = Path(__file__).with_name("hand_landmarker.task")
        if local.is_file():
            task = local
        elif args.no_download:
            task = args.data_root / "models" / "hand_landmarker.task"
    model = get_hand_landmarker_path(args.data_root, task)
    version = hashlib.sha256(model.read_bytes()).hexdigest()[:16]
    tag = f"v2-{args.size}-{mp.__version__}-{version}"
    args.detector = tag
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
    return mp, options


def prepare(args, samples, hashes, need_png):
    mp, options = detector_options(args)
    tag = args.detector
    coords, overlays = [], []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for i, (sample, digest) in enumerate(zip(samples, hashes), 1):
            rel = Path(tag) / sample.source / CLASS_ORDER[sample.label] / digest
            xyz_file = (args.data_root / "coordinates" / rel).with_suffix(".npy")
            png = (args.data_root / "mediapipe" / rel).with_suffix(".png")
            missing = xyz_file.with_suffix(".no_hand")
            image = None
            if args.reprocess_mediapipe or not (xyz_file.exists() or missing.exists()):
                image = rgb(sample.path, args.size)
                hands = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=image)).hand_landmarks
                xyz_file.parent.mkdir(parents=True, exist_ok=True)
                png.unlink(missing_ok=True)
                if hands:
                    xyz = validate_xyz(np.array([(p.x, p.y, p.z) for p in hands[0]]), sample.path)
                    tmp = xyz_file.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.save(stream, xyz)
                    tmp.replace(xyz_file)
                    missing.unlink(missing_ok=True)
                else:
                    xyz_file.unlink(missing_ok=True)
                    missing.touch()
            found = xyz_file.is_file()
            if found and need_png and not png.is_file():
                xyz = validate_xyz(np.load(xyz_file, allow_pickle=False), xyz_file)
                if image is None:
                    image = rgb(sample.path, args.size)
                png.parent.mkdir(parents=True, exist_ok=True)
                tmp = png.with_suffix(".tmp")
                Image.fromarray(draw(image, xyz)).save(tmp, format="PNG")
                tmp.replace(png)
            coords.append(Sample(xyz_file, sample.label, sample.source) if found else None)
            overlays.append(Sample(png, sample.label, sample.source) if found and need_png else None)
            if i % 1000 == 0 or i == len(samples):
                print(f"MediaPipe {i}/{len(samples)}", flush=True)
    return coords, overlays


class ASLDataset(Dataset):
    def __init__(self, samples, indices, transform, size):
        self.items = [samples[i] for i in indices]
        self.transform, self.size = transform, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        if self.transform is None:
            xyz = validate_xyz(np.load(item.path, allow_pickle=False), item.path)
            value = torch.from_numpy(xyz.reshape(63))
        else:
            with Image.open(item.path) as source:
                value = self.transform(source.convert("RGB"))
        return value, item.label


def make_transforms(
    normalization: str,
    horizontal_flip: bool,
    image_size: int = IMAGE_SIZE,
) -> tuple[transforms.Compose, transforms.Compose]:
    if normalization == "imagenet":
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    elif normalization == "half":
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    else:
        raise ValueError("normalization musi mieć wartość 'imagenet' albo 'half'.")
    train_ops: list[Any] = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    ]
    if horizontal_flip:
        train_ops.append(transforms.RandomHorizontalFlip())
    train_ops.extend([
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    eval_ops = [
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def load_model_spec(model_id: str, models_root: Path) -> tuple[dict[str, Any], Any]:
    path = models_root / model_id / "model_spec.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Brak {path}. Dodaj opis modelu model_spec.py; kontrakt jest opisany "
            "w docstringu na początku train_models_v2.py."
        )
    module_spec = importlib.util.spec_from_file_location(f"asl_model_{model_id}", path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Nie można załadować {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    spec = getattr(module, "SPEC", None)
    if not isinstance(spec, dict) or spec.get("id") != model_id:
        raise ValueError(f"{path} musi definiować SPEC dict z id={model_id!r}.")
    group = next(group for group, ids in MODEL_GROUPS.items() if model_id in ids)
    if spec.get("group") != group:
        raise ValueError(f"{model_id}: SPEC.group powinno być {group!r}.")
    if spec.get("view") not in {"plain", "mediapipe", "coordinates"}:
        raise ValueError(f"{model_id}: SPEC.view musi być plain, mediapipe albo coordinates.")
    if spec.get("input_kind") not in {"image", "coordinates"}:
        raise ValueError(f"{model_id}: SPEC.input_kind musi być image albo coordinates.")
    if not callable(getattr(module, "build_model", None)):
        raise ValueError(f"{path} musi udostępniać build_model(num_classes, input_shape).")
    return spec, module



class LandmarkNet(nn.Module):
    """Kolejność punktów MediaPipe od 0 do 20, po trzy cechy na krok."""
    def __init__(self, cell, classes):
        super().__init__()
        self.rnn = cell(3, 128, batch_first=True)
        self.head = nn.Linear(128, classes)

    def forward(self, x):
        sequence, _ = self.rnn(x.reshape(-1, 21, 3))
        return self.head(sequence[:, -1])


def builtin(model_id, num_classes, input_shape):
    from torchvision import models
    if model_id in MODEL_GROUPS["coordinates"]:
        cell = nn.GRU if model_id == "gru_landmarks" else nn.LSTM
        return LandmarkNet(cell, num_classes)
    arch = model_id.rsplit("_", 1)[0]
    if arch == "resnet18":
        return models.resnet18(weights=None, num_classes=num_classes)
    if arch == "squeezenet":
        return models.squeezenet1_1(weights=None, num_classes=num_classes)
    if arch == "mobilenet_v2":
        base = models.mobilenet_v2(weights=None)
        base.classifier = nn.Sequential(nn.Linear(base.last_channel, 512), nn.ReLU(),
                                        nn.Dropout(0.4), nn.Linear(512, num_classes))
        return base
    layers = []
    for a, b in zip((3, 16, 32, 64, 128), (16, 32, 64, 128, 256)):
        layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b),
                       nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, num_classes))


def architecture(model_id, root):
    from functools import partial
    group = next(g for g, ids in MODEL_GROUPS.items() if model_id in ids)
    view = "plain" if group == "raw" else group
    kind = "coordinates" if group == "coordinates" else "image"
    if (root / model_id / "model_spec.py").is_file():
        spec, module = load_model_spec(model_id, root)
        if (spec["view"], spec["input_kind"]) != (view, kind):
            raise ValueError(f"Niezgodny rodzaj danych w {model_id}")
        return spec, module
    spec = dict(id=model_id, group=group, view=view, input_kind=kind)
    if kind == "image":
        spec["normalization"] = "imagenet"
    return spec, SimpleNamespace(build_model=partial(builtin, model_id))


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum = correct = total = 0
    with torch.inference_mode():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        raise ValueError("Split walidacyjny/testowy jest pusty.")
    return loss_sum / total, correct / total


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **metadata,
    }, temporary)
    temporary.replace(path)



def save_confusion(folder, name, matrix, columns, title):
    """Zapisz liczebności i wykres bez potrzeby uruchamiania okna graficznego."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *columns])
        for label, row in zip(CLASS_ORDER, matrix):
            writer.writerow([label, *row.tolist()])

    fractions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig = Figure(figsize=(17, 15), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    heatmap = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(columns)), labels=columns, rotation=90)
    ax.set_yticks(range(len(CLASS_ORDER)), labels=CLASS_ORDER)
    ax.set_xlabel("Wynik rozpoznania")
    ax.set_ylabel("Klasa rzeczywista")
    ax.set_title(f"{folder.name} — {title} | zbiór testowy, n = {matrix.sum()}", pad=15)
    for i, j in zip(*matrix.nonzero()):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                color="white" if fractions[i, j] > 0.55 else "black")
    fig.colorbar(heatmap, ax=ax, shrink=0.75, label="Udział w klasie rzeczywistej")
    fig.savefig(folder / f"{name}.png", dpi=160)
    fig.clear()


@torch.inference_mode()
def final_metrics(model, loader, device, indices, missing, path):
    """Każdy wiersz odpowiada ID z manifestu, także gdy detekcja zawiodła."""
    model.eval()
    n = len(CLASS_ORDER)
    classifier = np.zeros((n, n), dtype=np.int64)
    columns = [*CLASS_ORDER, "UNKNOWN", "NO HAND"]
    pipeline = np.zeros((n, len(columns)), dtype=np.int64)
    cursor = hits = accepted = top1 = 0
    loss = 0.0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "true", "prediction", "confidence", "correct"])
        for i, label in missing:
            pipeline[label, -1] += 1
            writer.writerow([i, CLASS_ORDER[label], "NO HAND", "", 0])
        for x, y in loader:
            logits = model(x.to(device))
            loss += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
            conf, pred = logits.float().softmax(1).max(1)
            if not torch.isfinite(conf).all():
                raise ValueError("Niepoprawne wartości softmax")
            for label, guess, prob in zip(y.tolist(), pred.tolist(), conf.tolist()):
                ok = prob >= THRESHOLD
                classifier[label, guess] += 1
                pipeline[label, guess if ok else -2] += 1
                top1 += guess == label
                accepted += ok
                hits += ok and guess == label
                writer.writerow([indices[cursor], CLASS_ORDER[label],
                                 CLASS_ORDER[guess] if ok else "UNKNOWN", prob,
                                 int(ok and guess == label)])
                cursor += 1
    total = cursor + len(missing)
    save_confusion(path.parent, "test_classifier", classifier, CLASS_ORDER,
                   "Macierz pomyłek klasyfikatora (top-1)")
    save_confusion(path.parent, "test_pipeline", pipeline, columns,
                   f"Macierz pomyłek całego toru (próg {THRESHOLD:.0%})")
    return dict(N=total, M=cursor, K=len(missing), unknown=cursor-accepted,
                accepted=accepted, correct=hits, pipeline_accuracy=hits/total,
                accepted_accuracy=hits/accepted if accepted else None,
                classifier_top1=top1/cursor if cursor else None,
                test_loss=loss/cursor if cursor else None)


def build_training(args, module, input_shape):
    classes = CLASS_ORDER
    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = module.build_model(num_classes=len(classes), input_shape=input_shape).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_builder = getattr(module, "build_optimizer", None)
    optimizer = (optimizer_builder(model, args.learning_rate, args.weight_decay)
                 if callable(optimizer_builder) else
                 torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=2,
    )
    return device, model, criterion, optimizer, scheduler


def preflight(args, mid):
    seed_everything(args.seed)
    spec, module = architecture(mid, args.models_root)
    shape = (63,)
    if spec["input_kind"] == "image":
        make_transforms(spec.get("normalization", "imagenet"), args.horizontal_flip, args.size)
        shape = (3, args.size, args.size)
    device, model, criterion, optimizer, _ = build_training(args, module, shape)
    model.train()
    logits = model(torch.zeros((2, *shape), device=device))
    if logits.shape != (2, len(CLASS_ORDER)) or not torch.isfinite(logits).all():
        raise ValueError(f"Oczekiwano skończonych logitów (2, {len(CLASS_ORDER)})")
    criterion(logits, torch.zeros(2, dtype=torch.long, device=device)).backward()
    if not any(p.grad is not None for group in optimizer.param_groups for p in group["params"]):
        raise ValueError("Brak gradientów dla optymalizatora")
    print(f"[OK] {mid} {device} {shape}", flush=True)


def train_one(args, model_id, views, splits):
    seed_everything(args.seed)
    spec, module = architecture(model_id, args.models_root)
    samples = views[spec["view"]]
    classes = CLASS_ORDER
    train_ids, val_ids, test_ids = [[i for i in part if samples[i] is not None]
                                   for part in splits]
    missing = [(i, views["plain"][i].label) for i in splits[2] if samples[i] is None]
    if not train_ids or not val_ids:
        raise ValueError("Brak próbek treningowych lub walidacyjnych po detekcji.")
    train_tf = eval_tf = None
    input_shape = (63,)
    if spec["input_kind"] == "image":
        train_tf, eval_tf = make_transforms(spec.get("normalization", "imagenet"),
                                             args.horizontal_flip, args.size)
        input_shape = (3, args.size, args.size)
    train_ds = ASLDataset(samples, train_ids, train_tf, args.size)
    val_ds = ASLDataset(samples, val_ids, eval_tf, args.size)
    test_ds = ASLDataset(samples, test_ids, eval_tf, args.size)
    workers = min(args.workers, os.cpu_count() or 1)
    loader_args = {"batch_size": args.batch_size, "num_workers": workers,
                   "pin_memory": torch.cuda.is_available(), "persistent_workers": False}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    device, model, criterion, optimizer, scheduler = build_training(args, module, input_shape)
    checkpoint_path = args.output_dir / model_id / "best_model.pth"
    metadata = {
        "model_id": model_id, "classes": classes, "image_size": args.size,
        "input_kind": spec["input_kind"], "view": spec["view"],
        "normalization": spec.get("normalization", "imagenet") if train_tf else None,
        "split": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "input_shape": input_shape, "threshold": THRESHOLD, "detector": None if spec["view"] == "plain" else args.detector,
        "architecture": getattr(module, "__file__", "builtin"), "test_total": len(splits[2]), "seed": args.seed,
    }
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    started = time.time()
    print(f"\n[{model_id}] device={device}, input={input_shape}, classes={len(classes)}")
    print("Train, val, test po filtracji", len(train_ids), len(val_ids), len(test_ids))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history = checkpoint_path.parent / "history.csv"
    last = history.with_name("last.pth")
    records = []
    elapsed = 0.0
    if args.resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != args.signatures[model_id] or state["split"] != metadata["split"]:
            raise ValueError("Niezgodny checkpoint lub podział danych")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_epoch, best_loss = state["best_epoch"], state["best_val_loss"]
        stale_epochs, records = state["stale_epochs"], state["history"]
        elapsed = state["seconds"]
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        print(f"[{model_id}] Wczytano epokę {len(records)}", flush=True)
        del state
    (history.parent / "completed.json").unlink(missing_ok=True)
    with history.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr"])
        writer.writerows(records)

    for epoch in range(len(records) + 1, args.epochs + 1):
        if stale_epochs >= args.patience:
            break
        # Powtarzalna kolejność próbek i augmentacji także po restarcie.
        seed_everything((args.seed + epoch) % 2**32)
        model.train()
        train_loss_sum = correct = total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        train_loss, train_acc = train_loss_sum / total, correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Nieskończona strata lub NaN")
        with history.open("a", newline="") as stream:
            records.append([epoch, train_loss, train_acc, val_loss, val_acc, optimizer.param_groups[0]["lr"]])
            csv.writer(stream).writerow(records[-1])
        scheduler.step(val_loss)
        print(f"[{model_id}] epoch {epoch:03d}/{args.epochs} | "
              f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"val loss={val_loss:.4f} acc={val_acc:.4f}")
        if val_loss < best_loss:
            best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
            save_checkpoint(checkpoint_path, model, {
                **metadata, "best_epoch": epoch, "best_val_loss": val_loss,
                "best_val_accuracy": val_acc,
            })
        else:
            stale_epochs += 1
        save_checkpoint(last, model, {
            **metadata, "epoch": epoch, "history": records, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "stale_epochs": stale_epochs,
            "best_epoch": best_epoch, "best_val_loss": best_loss,
            "seconds": elapsed + time.time() - started, "signature": args.signatures[model_id],
        })
        if stale_epochs >= args.patience:
            print(f"[{model_id}] early stopping: {args.patience} epok bez poprawy.")
            break


    best = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    metrics = final_metrics(model, test_loader, device, test_ids, missing,
                            checkpoint_path.parent / "predictions.csv")
    result = dict(model_id=model_id, best_epoch=best_epoch, best_val_loss=best_loss,
                  best_val_accuracy=best["best_val_accuracy"], seconds=elapsed+time.time()-started,
                  train_samples=len(train_ids), val_samples=len(val_ids), **metrics)
    (checkpoint_path.parent / "metrics.json").write_text(json.dumps(result, indent=2))
    atomic_json(checkpoint_path.parent / "completed.json", {"signature": args.signatures[model_id]})
    print(model_id, result)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Przygotowanie danych i trening ASL")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Przygotuj wszystkie reprezentacje")
    one = commands.add_parser("one", help="Trenuj wybrany model")
    one.add_argument("--model", choices=MODEL_IDS, required=True)
    group = commands.add_parser("group", help="Trenuj grupę")
    group.add_argument("--group", choices=MODEL_GROUPS, required=True)
    commands.add_parser("all", help="Trenuj wszystkie modele kolejno")
    for command in commands.choices.values():
        command.add_argument("--size", type=int, choices=(224, 320), default=IMAGE_SIZE)
        command.add_argument("--data-root", type=Path, default=Path("data"))
        command.add_argument("--output-dir", type=Path, default=Path("runs_v2"))
        command.add_argument("--seed", type=int, default=SEED)
        command.add_argument("--include-synthetic", action="store_true",
                             help="Dodaj wyłącznie rendery z katalogów lit dla liter A–Z.")
        command.add_argument("--no-download", action="store_true")
        command.add_argument("--landmarker-model", type=Path)
        command.add_argument("--reprocess-mediapipe", action="store_true")
        command.add_argument("--check", action="store_true", help="Sprawdź środowisko i dane bez treningu")
        if command is prep:
            continue
        command.add_argument("--resume", action="store_true", help="Wznów zapisane epoki")
        command.add_argument("--skip-completed", action="store_true", help="Pomiń gotowe modele")
        command.add_argument("--run-dir", type=Path, help="Poprzedni katalog z config.json")
        command.add_argument("--models-root", type=Path, default=Path("../models"))
        command.add_argument("--horizontal-flip", action="store_true")
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--epochs", type=int, default=EPOCHS)
        command.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
        command.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        command.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
        command.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if not 0 <= args.seed < 2**32:
        parser.error("Seed poza zakresem uint32")
    if args.command != "prepare" and (
        min(args.epochs, args.patience, args.batch_size) < 1 or args.workers < 0
        or args.learning_rate <= 0 or args.weight_decay < 0
    ):
        parser.error("Niepoprawne parametry treningu")
    if getattr(args, "run_dir", None) and not (args.resume or args.skip_completed):
        parser.error("--run-dir wymaga --resume lub --skip-completed")
    return args



def atomic_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, default=str, indent=2), encoding="utf-8")
    tmp.replace(path)


def failure(folder, stage, error):
    message = f"[{datetime.now().isoformat()}] {stage} — {error}"
    if "libGLESv2.so.2" in str(error):
        message += " (Debian/Ubuntu: sudo apt install libgles2)"
    print(message, file=sys.stderr, flush=True)
    with (folder / "errors.log").open("a", encoding="utf-8") as file:
        print(message, file=file)
        traceback.print_exc(file=file)


def signature(args, mid, data_id):
    spec = args.models_root / mid / "model_spec.py"
    settings = {name: getattr(args, name) for name in (
        "seed", "size", "include_synthetic", "horizontal_flip", "batch_size",
        "learning_rate", "weight_decay", "patience", "epochs", "workers")}
    settings.update(model=mid, data=data_id, threshold=THRESHOLD, classes=CLASS_ORDER,
                    spec=hashlib.sha256(spec.read_bytes()).hexdigest() if spec.is_file() else "builtin-v2",
                    detector=None if mid in MODEL_GROUPS["raw"] else args.detector)
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def select_run(args):
    if not (args.resume or args.skip_completed):
        return
    base = args.output_dir
    if args.run_dir:
        candidates = [args.run_dir]
    elif (base / "config.json").is_file():
        candidates = [base]
    else:
        candidates = sorted((p.parent for p in base.glob("*/config.json")), reverse=True)
    for folder in candidates:
        try:
            config = json.loads((folder / "config.json").read_text())
        except (OSError, ValueError):
            continue
        previous = config.get("signatures", {})
        if config.get("selected") != args.selected:
            continue
        if any(previous.get(mid) not in (None, sig) for mid, sig in args.signatures.items()):
            continue
        args.signatures = {**previous, **args.signatures}
        args.reusing = True
        args.output_dir = folder
        print("Wybrano eksperyment", folder, flush=True)
        return
    if args.run_dir or (base / "config.json").is_file():
        raise ValueError("Brak zgodnego config.json. Sprawdź dane, modele i parametry.")
    print("Brak zgodnego eksperymentu. Rozpoczynam nowy.", flush=True)


def completed(folder, sig):
    required = ("metrics.json", "best_model.pth", "history.csv", "predictions.csv",
                "test_classifier.png", "test_classifier.csv", "test_pipeline.png", "test_pipeline.csv")
    try:
        marker = json.loads((folder / "completed.json").read_text())
        if marker["signature"] == sig and all((folder / f).stat().st_size for f in required):
            return json.loads((folder / "metrics.json").read_text())
    except (OSError, ValueError, KeyError):
        pass
    return None


def write_manifest(args, samples, hashes, splits, views):
    coords = views.get("coordinates")
    with (args.output_dir / "manifest.csv.tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "split", "dataset", "class", "sha256", "detection", *views])
        for name, part in zip(PARTS, splits):
            for i in part:
                status = "unused" if coords is None else (
                    "detected" if coords[i] else "NO HAND")
                writer.writerow([i, name, samples[i].source, CLASS_ORDER[samples[i].label],
                                 hashes[i], status, *(v[i].path if v[i] else "" for v in views.values())])
    (args.output_dir / "manifest.csv.tmp").replace(args.output_dir / "manifest.csv")


def execute(args, ids):
    if args.command != "prepare":
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        FigureCanvasAgg(Figure()).draw()
    samples, hashes = originals(args)
    splits = split_samples(samples, hashes, args.seed)
    if not all(splits):
        raise ValueError("Potrzebne są niepuste części train, val oraz test.")
    print("Podział train/val/test", *(len(p) for p in splits), flush=True)
    digest = hashlib.sha256()
    for part, indices in enumerate(splits):
        for i in indices:
            item = samples[i]
            digest.update(f"{part}|{i}|{item.source}|{item.label}|{hashes[i]}".encode())
        with Image.open(samples[indices[0]].path) as image:
            image.convert("RGB").load()

    views = {"plain": samples}
    args.detector = None
    failed = []
    active = []
    if args.command != "prepare":
        for mid in ids:
            try:
                preflight(args, mid)
                active.append(mid)
            except Exception as exc:
                failed.append(mid)
                failure(args.output_dir, mid, exc)
    else:
        active = list(ids)

    dependent = [mid for mid in active if mid not in MODEL_GROUPS["raw"]]
    if dependent:
        try:
            mp, options = detector_options(args)
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
                image = rgb(samples[0].path, args.size)
                detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
            print("[OK] MediaPipe i OpenCV", flush=True)
            if not args.check:
                need_png = any(mid in MODEL_GROUPS["mediapipe"] for mid in dependent)
                coords, overlays = prepare(args, samples, hashes, need_png)
                views["coordinates"] = coords
                if need_png:
                    views["mediapipe"] = overlays
                digest_xyz = digest.copy()
                digest_xyz.update(bytes(x is not None for x in coords))
                args.detector += "-" + digest_xyz.hexdigest()
                if any(not any(coords[i] for i in part) for part in splits[:2]):
                    raise ValueError("Brak detekcji w treningu lub walidacji")
        except Exception as exc:
            failure(args.output_dir, "MediaPipe — " + ", ".join(dependent), exc)
            failed.extend(dependent)
            active = [mid for mid in active if mid not in dependent]
            args.detector = None
    if args.check:
        print("Sprawdzanie zakończone. Niedostępne modele", failed)
        return int(bool(failed))
    if not active:
        return 1

    args.selected = list(ids)
    args.signatures = {}
    if args.command != "prepare":
        args.signatures = {mid: signature(args, mid, digest.hexdigest()) for mid in active}
        old_folder = args.output_dir
        select_run(args)
        if args.output_dir != old_folder and failed:
            print("Błędy kontroli wstępnej zapisano w", old_folder / "errors.log")
    if not args.reusing:
        args.output_dir /= datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.output_dir.mkdir(parents=True)
    print("Katalog wyników", args.output_dir, flush=True)
    config = dict(vars(args), classes=CLASS_ORDER, ratios=SPLIT_RATIOS, threshold=THRESHOLD)
    if not (args.output_dir / "manifest.csv").exists() or "coordinates" in views:
        write_manifest(args, samples, hashes, splits, views)
    elif args.reusing:
        previous = json.loads((args.output_dir / "config.json").read_text())
        config["detector"] = previous.get("detector")
    atomic_json(args.output_dir / "config.json", config)
    if args.command == "prepare":
        return int(bool(failed))

    results = {}
    for mid in ids:
        if mid in args.signatures:
            done = completed(args.output_dir / mid, args.signatures[mid])
            if done:
                results[mid] = done
    for mid in active:
        folder = args.output_dir / mid
        if mid in results:
            print(f"[{mid}] Pominięto ukończony model")
            continue
        try:
            if folder.exists() and not args.resume:
                folder.rename(folder.with_name(mid + ".partial-" + datetime.now().strftime("%Y%m%d%H%M%S%f")))
            results[mid] = train_one(args, mid, views, splits)
        except Exception as exc:
            failed.append(mid)
            failure(args.output_dir, mid, exc)
            continue
        finally:
            if results:
                tmp = args.output_dir / "summary.csv.tmp"
                with tmp.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(next(iter(results.values()))))
                    writer.writeheader()
                    writer.writerows(results.values())
                tmp.replace(args.output_dir / "summary.csv")
    if failed:
        print("Nieudane modele", ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


def main():
    args = parse_args()
    if args.command == "one":
        ids = (args.model,)
    elif args.command == "group":
        ids = MODEL_GROUPS[args.group]
    else:
        ids = MODEL_IDS
    args.reusing = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        return execute(args, ids)
    except KeyboardInterrupt:
        print("Przerwano. Użyj --resume z tymi samymi ustawieniami.", file=sys.stderr)
        return 130
    except Exception as exc:
        failure(args.output_dir, "Przygotowanie", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
