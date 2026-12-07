#!/usr/bin/env python3
"""Wspólny runner treningowy dla modeli ASL.

Zasady wspólne: wejście zdjęć 320x320, split 70/15/15, maksymalnie 100 epok,
early stopping po 10 epokach bez poprawy loss walidacyjnego. Każda architektura
ma plik models/<model-id>/model_spec.py, który udostępnia SPEC oraz
build_model(num_classes, input_shape). Opcjonalny build_optimizer(model, lr,
weight_decay) pozwala zachować optimizer specyficzny dla architektury.

Przykłady:
  python train_models.py one --model resnet18_plain
  python train_models.py group --group raw --include-synthetic
  python train_models.py all --include-synthetic
  python train_models.py evaluate --model resnet18_plain --checkpoint runs/resnet18_plain/best_model.pth --data data/test

CLI — tryb uruchomienia (wymagany jeden):
  one --model ID
      Trenuje jeden model. ID musi być jednym z identyfikatorów w MODEL_IDS.
  group --group NAZWA
      Trenuje grupę modeli: raw (4 modele zdjęć surowych),
                            mediapipe (4 modele obrazów ze szkieletem)
                            coordinates (2 modele współrzędnych).
  all
      Trenuje wszystkie 10 modeli po kolei.
  evaluate
      Ocenia istniejący checkpoint na zewnętrznym katalogu testowym. Wybór
      --model wskazuje architekturę przez plik model_spec.py.

CLI — argumenty wspólne dla one, group i all:
  --data-root ŚCIEŻKA
      Katalog danych; domyślnie ./data względem bieżącego katalogu. Zawiera
      raw/, mediapipe/, coordinates/ i models/ dla hand_landmarker.task.
  --models-root ŚCIEŻKA
      Katalog specyfikacji modeli; domyślnie ./models. Runner szuka
      <models-root>/<model-id>/model_spec.py.
  --output-dir ŚCIEŻKA
      Katalog checkpointów i raportów; domyślnie ./runs.
  --include-synthetic
      Dołącza dataset allexmendes/asl-alphabet-synthetic. Dla widoku raw runner
      pobiera zdjęcia; dla mediapipe także je przetwarza; dla coordinates
      oczekuje gotowych współrzędnych w data/coordinates/asl-alphabet-synthetic.
  --no-download
      Nie pobiera brakujących datasetów przez KaggleHub. Wymaga dostępnych
      lokalnie danych surowych (widoki raw i mediapipe) lub współrzędnych
      (widok coordinates).
  --landmarker-model ŚCIEŻKA
      Używa wskazanego pliku hand_landmarker.task. Bez tej opcji runner użyje
      data/models/hand_landmarker.task, pobierając go tam, jeśli go brakuje.
  --reprocess-mediapipe
      Wymusza ponowne przetworzenie surowych zdjęć, także jeśli istnieje znacznik
      ukończenia. Przydatne po zmianie źródła lub ustawień MediaPipe.
  --horizontal-flip
      Włącza losowe odbicie poziome w augmentacji zdjęć treningowych; domyślnie
      wyłączone.
  --epochs LICZBA
      Maksymalna liczba epok; domyślnie 100.
  --patience LICZBA
      Liczba epok bez poprawy lossu walidacyjnego przed early stoppingiem;
      domyślnie 10.
  --batch-size LICZBA
      Liczba próbek w batchu; domyślnie 32.
  --learning-rate LICZBA
      Learning rate; domyślnie 0.0001.
  --weight-decay LICZBA
      Weight decay domyślnego optymalizatora AdamW; domyślnie 0.0001. Jeśli model
      definiuje własny build_optimizer, wartość jest przekazywana tej funkcji.
  --seed LICZBA
      Seed generatorów losowych i podziału danych; domyślnie 42.
  --workers LICZBA
      Liczba procesów DataLoadera; domyślnie maksymalnie 4 lub liczba dostępnych
      CPU, jeśli jest mniejsza.
  --test-data ŚCIEŻKA
      Włącza dodatkowy test po treningu na wskazanym katalogu z klasami.
  --test-size LICZBA
      Rozmiar zdjęć w dodatkowym teście; domyślnie 320.
  --test-skeleton
      Wykrywa dłoń przez MediaPipe i nakłada szkielet także podczas dodatkowego
      testu; brak wykrytej dłoni jest zapisywany jako "brak dloni".
  --test-hand-model ŚCIEŻKA
      Plik Hand Landmarker dla dodatkowego testu; domyślnie data/models/hand_landmarker.task.
  --test-num-hands LICZBA
      Maksymalna liczba wykrywanych dłoni podczas dodatkowego testu; domyślnie 1.
  --test-out PREFIKS
      Prefiks plików raportu; domyślnie runs/<model-id>/external_test. Dla grupy
      do wskazanego prefiksu dodawany jest identyfikator modelu.

CLI — argumenty trybu evaluate:
  --model ID
      Wymagany identyfikator modelu; jego model_spec.py tworzy odpowiednią sieć.
  --checkpoint ŚCIEŻKA
      Wymagany plik .pth z wagami modelu.
  --data ŚCIEŻKA
      Wymagany katalog testowy z podfolderami klas, np. Test_Alphabet/<klasa>/*.
  --size LICZBA
      Rozmiar wejścia; domyślnie 320.
  --skeleton
      Uruchamia MediaPipe dla każdego zdjęcia, rysuje szkielet przed predykcją
      i raportuje przypadki, w których nie wykryto dłoni.
  --hand-model ŚCIEŻKA
      Plik Hand Landmarker; domyślnie data/models/hand_landmarker.task.
  --num-hands LICZBA
      Maksymalna liczba wykrywanych dłoni; domyślnie 1.
  --out PREFIKS
      Prefiks plików raportu; domyślnie ./wyniki.
  --models-root ŚCIEŻKA
      Katalog z model_spec.py; domyślnie ./models.
  --data-root ŚCIEŻKA
      Katalog danych i domyślnego modelu Hand Landmarker; domyślnie ./data.

Ocena zapisuje macierz pomyłek jako PNG i CSV, raport precision/recall/F1 jako
CSV oraz predykcje każdego obrazu jako CSV. Modele współrzędnych nie obsługują
tej oceny obrazowej. Do PNG potrzebny jest matplotlib; do testu ze szkieletem
pakiet mediapipe.

Dane lokalne: data/raw/<source-id>/<class>/<image>, analogicznie
 data/mediapipe/<source-id>/<class>/<image> i
 data/coordinates/<source-id>/<class>/<features.npy>. Dla modeli mediapipe
runner pobiera lub odczytuje surowe zdjęcia, nakłada szkielety i zapisuje PNG
w data/mediapipe. Źródła surowe z KaggleHub są używane z jego cache; nie są
kopiowane do data/raw.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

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
NO_HAND_LABEL = "brak dloni"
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
_FORCED_MEDIAPIPE_THIS_RUN: set[Path] = set()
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


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    source: str


def canonical_class(name: str) -> str:
    if name.strip().lower() in {"blank", "none", "no_sign"}:
        return "nothing"
    return name.strip()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_class_root(root: Path, extensions: set[str]) -> Path | None:
    if not root.is_dir():
        return None
    candidates = [root, *(path for path in root.rglob("*") if path.is_dir())]
    for candidate in candidates:
        class_dirs = [path for path in candidate.iterdir() if path.is_dir()]
        if len(class_dirs) >= 2 and any(
            any(file.is_file() and file.suffix.lower() in extensions for file in folder.iterdir())
            for folder in class_dirs
        ):
            return candidate
    return None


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


def _draw_hand_skeleton(image: Image.Image, hand_landmarks: list[Any]) -> Image.Image:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for hand in hand_landmarks:
        points = [
            (max(0, min(IMAGE_SIZE - 1, int(point.x * IMAGE_SIZE))),
             max(0, min(IMAGE_SIZE - 1, int(point.y * IMAGE_SIZE))))
            for point in hand
        ]
        for start, end in HAND_CONNECTIONS:
            draw.line((points[start], points[end]), fill=(0, 255, 0), width=2)
        for x, y in points:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 0, 0))
    return image


def prepare_mediapipe_dataset(
    source_name: str,
    source_root: Path,
    output_root: Path,
    data_root: Path,
    requested_model_path: Path | None,
    force: bool = False,
) -> Path:
    """Przetwarzaj zdjęcia resumowalnie, zapisując znalezione dłonie jako PNG."""
    completion_marker = output_root / ".preprocessing_complete"
    if completion_marker.is_file() and not force:
        return output_root

    image_paths = sorted(
        path for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"Brak zdjęć w źródle {source_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    # Zachowaj katalogi klas także wtedy, gdy wszystkie zdjęcia klasy nie mają detekcji.
    for class_dir in source_root.iterdir():
        if class_dir.is_dir():
            (output_root / class_dir.name).mkdir(parents=True, exist_ok=True)

    manifest_path = output_root / ".mediapipe_manifest.jsonl"
    completed: dict[str, tuple[int, int, bool]] = {}
    if manifest_path.is_file() and not force:
        with manifest_path.open(encoding="utf-8") as manifest:
            for line in manifest:
                try:
                    row = json.loads(line)
                    completed[row["relative_path"]] = (
                        row["size"], row["mtime_ns"], row["found"],
                    )
                except (KeyError, json.JSONDecodeError):
                    continue

    tasks = []
    for source_path in image_paths:
        relative = source_path.relative_to(source_root)
        output_path = (output_root / relative).with_suffix(".png")
        stat = source_path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        previous = completed.get(relative.as_posix())
        if not force and previous is not None and previous[:2] == signature:
            # Poprzedni wynik "bez dłoni" też jest ukończony; wykryty wymaga pliku.
            if previous[2] is False or output_path.is_file():
                continue
        tasks.append((source_path, output_path, relative.as_posix(), signature))

    if not tasks:
        completion_marker.write_text("complete\n", encoding="utf-8")
        print(f"[mediapipe] {source_name}: wszystkie zdjęcia są już przetworzone.")
        return output_root

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Brak mediapipe. Zainstaluj mediapipe, aby przygotować widok ze szkieletem."
        ) from exc

    model_path = get_hand_landmarker_path(data_root, requested_model_path)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    found_count = no_hand_count = error_count = 0
    print(f"[mediapipe] {source_name}: {len(tasks)} zdjęć do przygotowania -> {output_root}")
    with manifest_path.open("a", encoding="utf-8") as manifest:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            try:
                for position, (source_path, output_path, relative, signature) in enumerate(tasks, 1):
                    found = False
                    sample_error = False
                    try:
                        with Image.open(source_path) as source:
                            image = source.convert("RGB").resize(
                                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR,
                            )
                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=np.array(image),
                        )
                        result = landmarker.detect(mp_image)
                        if result.hand_landmarks:
                            image = _draw_hand_skeleton(image, result.hand_landmarks)
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            temporary_path = output_path.with_name(output_path.stem + ".tmp.png")
                            image.save(temporary_path, format="PNG")
                            temporary_path.replace(output_path)
                            found = True
                            found_count += 1
                        else:
                            output_path.unlink(missing_ok=True)
                            no_hand_count += 1
                    except Exception as exc:
                        sample_error = True
                        output_path.unlink(missing_ok=True)
                        error_count += 1
                        print(f"\n[mediapipe] Błąd dla {source_path}: {exc}", file=sys.stderr)
                    if not sample_error:
                        # Błędy nie są oznaczane jako ukończone; ponowny start spróbuje je ponownie.
                        record = {
                            "relative_path": relative,
                            "size": signature[0],
                            "mtime_ns": signature[1],
                            "found": found,
                        }
                        manifest.write(json.dumps(record) + "\n")
                    if position % 250 == 0 or position == len(tasks):
                        manifest.flush()
                        print(
                            f"[mediapipe] {source_name}: {position}/{len(tasks)} "
                            f"(zapisane={found_count}, bez dłoni={no_hand_count}, błędy={error_count})",
                            flush=True,
                        )
            except KeyboardInterrupt:
                manifest.flush()
                print(f"\n[mediapipe] Przerwano {source_name}; można wznowić bez utraty zapisanych wyników.")
                raise

    if error_count == 0:
        completion_marker.write_text("complete\n", encoding="utf-8")
    print(
        f"[mediapipe] {source_name}: zapisano {found_count}, bez dłoni "
        f"{no_hand_count}, błędy {error_count}."
    )
    return output_root


def get_dataset_roots(spec: dict[str, Any], data_root: Path, include_synthetic: bool,
                      download: bool, landmarker_model: Path | None = None,
                      force_mediapipe: bool = False) -> list[tuple[str, Path]]:
    view = spec["view"]
    if view not in {"plain", "mediapipe", "coordinates"}:
        raise ValueError(f"Nieznany view w model_spec.py: {view}")
    base = data_root / ("raw" if view == "plain" else view)
    resolved = []
    if view == "plain":
        keys = [key for key in DATASETS if key != SYNTHETIC_DATASET]
        if include_synthetic:
            keys.append(SYNTHETIC_DATASET)
        for key in keys:
            local = base / key
            if not local.exists() and download:
                local = kaggle_download(key)
            root = _find_class_root(local, IMAGE_EXTENSIONS)
            if root:
                resolved.append((key, root))
            elif local.exists():
                print(f"[data] Pomijam {local}: nie znaleziono folderów klas i plików.")
    elif view == "mediapipe":
        keys = [key for key in DATASETS if key != SYNTHETIC_DATASET]
        if include_synthetic:
            keys.append(SYNTHETIC_DATASET)
        for key in keys:
            output_root = base / key
            marker = output_root / ".preprocessing_complete"
            if marker.is_file() and (
                not force_mediapipe or output_root in _FORCED_MEDIAPIPE_THIS_RUN
            ):
                root = _find_class_root(output_root, IMAGE_EXTENSIONS)
                if root:
                    resolved.append((key, root))
                    continue
            source_location = data_root / "raw" / key
            if not source_location.exists() and download:
                source_location = kaggle_download(key)
            source_root = _find_class_root(source_location, IMAGE_EXTENSIONS)
            if source_root is not None:
                # W trybie grupowym po przygotowaniu jednego modelu kolejne korzystają z cache.
                force_this_view = force_mediapipe and output_root not in _FORCED_MEDIAPIPE_THIS_RUN
                prepare_mediapipe_dataset(
                    key, source_root, output_root, data_root,
                    landmarker_model, force=force_this_view,
                )
                if force_this_view:
                    _FORCED_MEDIAPIPE_THIS_RUN.add(output_root)
                root = _find_class_root(output_root, IMAGE_EXTENSIONS)
                if root:
                    resolved.append((key, root))
            else:
                root = _find_class_root(output_root, IMAGE_EXTENSIONS)
                if root:
                    resolved.append((key, root))
    else:
        keys = [key for key in DATASETS if key != SYNTHETIC_DATASET]
        if include_synthetic:
            keys.append(SYNTHETIC_DATASET)
        for key in keys:
            local = base / key
            root = _find_class_root(local, {".npy", ".npz"})
            if root:
                resolved.append((key, root))
    if not resolved:
        raise FileNotFoundError(
            f"Brak danych dla view={view!r} w {base}. Oczekiwany układ: "
            "<data-root>/<view>/<source>/<class>/<sample>."
        )
    return resolved


def load_samples(roots: list[tuple[str, Path]], input_kind: str) -> tuple[list[Sample], list[str]]:
    extensions = IMAGE_EXTENSIONS if input_kind == "image" else {".npy", ".npz"}
    entries: list[tuple[Path, str, str]] = []
    class_names: set[str] = set()
    for source, root in roots:
        for folder in sorted(path for path in root.iterdir() if path.is_dir()):
            label = canonical_class(folder.name)
            class_names.add(label)
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in extensions:
                    entries.append((path, label, source))
    classes = [name for name in CLASS_ORDER if name in class_names]
    classes.extend(sorted(class_names - set(classes)))
    if len(classes) < 2:
        raise ValueError(f"Potrzebne są co najmniej 2 klasy, znaleziono: {classes}")
    label_index = {name: index for index, name in enumerate(classes)}
    samples = [Sample(path, label_index[label], source) for path, label, source in entries]
    if not samples:
        raise ValueError("Nie znaleziono plików wejściowych w katalogach klas.")
    return samples, classes


def content_hash(path: Path) -> str:
    digest = hashlib.sha1()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return str(path.resolve())


def split_samples(samples: list[Sample], seed: int) -> tuple[list[int], list[int], list[int]]:
    """Split stratyfikowany; identyczne pliki nie trafiają do różnych części."""
    groups_by_class: dict[int, dict[str, list[int]]] = {}
    for index, sample in enumerate(samples):
        groups_by_class.setdefault(sample.label, {}).setdefault(content_hash(sample.path), []).append(index)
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


class ASLDataset(Dataset):
    def __init__(self, samples: list[Sample], indices: Iterable[int], input_kind: str,
                 transform: transforms.Compose | None = None):
        self.samples, self.indices = samples, list(indices)
        self.input_kind, self.transform = input_kind, transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[self.indices[index]]
        if self.input_kind == "image":
            with Image.open(sample.path) as image:
                value: Any = image.convert("RGB")
            if self.transform is not None:
                value = self.transform(value)
        else:
            array = np.load(sample.path, allow_pickle=False)
            if isinstance(array, np.lib.npyio.NpzFile):
                key = next((name for name in ("coordinates", "landmarks", "features") if name in array), array.files[0])
                array = array[key]
            value = torch.as_tensor(np.asarray(array, dtype=np.float32).reshape(-1))
        return value, sample.label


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
            "w docstringu na początku train_models.py."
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


def load_evaluation_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], list[str] | None]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    classes = None
    if isinstance(checkpoint, dict):
        classes = checkpoint.get("classes")
        for key in ("model_state_dict", "state_dict"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint nie zawiera słownika wag: {path}")
    return checkpoint, list(classes) if classes else None


def list_evaluation_images(data_dir: Path, classes: list[str]) -> list[tuple[Path, str]]:
    items = []
    for path in sorted(data_dir.glob("*/*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        class_name = canonical_class(path.parent.name)
        if class_name in classes:
            items.append((path, class_name))
    return items


def plot_confusion_matrix(
    matrix: np.ndarray,
    row_labels: list[str],
    column_labels: list[str],
    title: str,
    path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Brak matplotlib. Zainstaluj matplotlib, aby zapisać macierz pomyłek PNG."
        ) from exc
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(max(10, len(column_labels) * 0.55),
                                        max(8, len(row_labels) * 0.48)))
    axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(column_labels)))
    axis.set_xticklabels(column_labels, rotation=90)
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels)
    axis.set_xlabel("przewidziana klasa")
    axis.set_ylabel("prawdziwa klasa")
    axis.set_title(title)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            if matrix[row, column]:
                axis.text(
                    column, row, int(matrix[row, column]),
                    ha="center", va="center", fontsize=7,
                    color="white" if normalized[row, column] > 0.5 else "black",
                )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_checkpoint(
    model_id: str,
    checkpoint_path: Path,
    data_dir: Path,
    models_root: Path,
    data_root: Path,
    output_prefix: Path,
    image_size: int = IMAGE_SIZE,
    skeleton: bool = False,
    hand_model: Path | None = None,
    num_hands: int = 1,
) -> dict[str, Any]:
    if image_size < 1:
        raise ValueError("--size musi być większe od zera.")
    if num_hands < 1:
        raise ValueError("--num-hands musi być większe od zera.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono checkpointu: {checkpoint_path}")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Nie znaleziono katalogu testowego: {data_dir}")

    spec, module = load_model_spec(model_id, models_root)
    if spec["input_kind"] != "image":
        raise ValueError("Ocena z testV2.py obsługuje modele obrazowe, nie modele współrzędnych.")
    state_dict, checkpoint_classes = load_evaluation_checkpoint(checkpoint_path)
    classes = checkpoint_classes or CLASS_ORDER.copy()
    input_shape = (3, image_size, image_size)
    model = module.build_model(num_classes=len(classes), input_shape=input_shape)
    model.load_state_dict(state_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    model.to(device).eval()
    _, eval_transform = make_transforms(
        spec.get("normalization", "imagenet"), False, image_size=image_size,
    )

    items = list_evaluation_images(data_dir, classes)
    if not items:
        raise ValueError(f"Nie znaleziono zdjęć klas modelu w {data_dir}")
    present = [class_name for class_name in classes
               if any(label == class_name for _, label in items)]
    columns = classes + ([NO_HAND_LABEL] if skeleton else [])
    matrix = np.zeros((len(present), len(columns)), dtype=np.int64)
    rows: list[tuple[str, str, str, str, int]] = []

    landmarker = None
    if skeleton:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Brak mediapipe. Zainstaluj mediapipe dla oceny ze szkieletem.") from exc
        landmarker_path = get_hand_landmarker_path(data_root, hand_model)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=landmarker_path.read_bytes(),
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    try:
        with torch.inference_mode():
            for index, (path, true_label) in enumerate(items, 1):
                try:
                    with Image.open(path) as source:
                        image = source.convert("RGB").resize(
                            (image_size, image_size), Image.Resampling.BILINEAR,
                        )
                except Exception as exc:
                    print(f"[evaluate] Pomijam nieczytelny plik {path}: {exc}")
                    continue
                if skeleton:
                    import mediapipe as mp
                    hands = landmarker.detect(mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(np.asarray(image)),
                    )).hand_landmarks
                    if not hands:
                        predicted_label, confidence = NO_HAND_LABEL, 0.0
                    else:
                        image = _draw_hand_skeleton(image, hands)
                        probabilities = torch.softmax(
                            model(eval_transform(image).unsqueeze(0).to(device)), dim=1,
                        )[0]
                        prediction = int(probabilities.argmax().item())
                        predicted_label = classes[prediction]
                        confidence = float(probabilities[prediction].item())
                else:
                    probabilities = torch.softmax(
                        model(eval_transform(image).unsqueeze(0).to(device)), dim=1,
                    )[0]
                    prediction = int(probabilities.argmax().item())
                    predicted_label = classes[prediction]
                    confidence = float(probabilities[prediction].item())
                correct = predicted_label == true_label or (
                    predicted_label == NO_HAND_LABEL and true_label == "nothing"
                )
                matrix[present.index(true_label), columns.index(predicted_label)] += 1
                rows.append((path.name, true_label, predicted_label, f"{confidence:.3f}", int(correct)))
                if index % 100 == 0 or index == len(items):
                    print(f"[evaluate] {index}/{len(items)}", flush=True)
    finally:
        if landmarker is not None:
            landmarker.close()

    total = len(rows)
    if total == 0:
        raise ValueError("Nie udało się przetworzyć żadnego zdjęcia testowego.")
    correct_total = sum(row[4] for row in rows)
    classified = [row for row in rows if row[2] != NO_HAND_LABEL]
    print(f"\n[evaluate] accuracy końcowe: {correct_total / total:.3f} ({correct_total}/{total})")
    if skeleton:
        classified_correct = sum(row[1] == row[2] for row in classified)
        print(f"[evaluate] accuracy dla wykrytych dłoni: "
              f"{classified_correct / max(len(classified), 1):.3f} "
              f"({classified_correct}/{len(classified)})")
        print(f"[evaluate] brak wykrytej dłoni: {total - len(classified)} zdjęć")

    report = []
    for class_name in present:
        tp = sum(1 for row in rows if row[1] == class_name and row[4])
        support = sum(1 for row in rows if row[1] == class_name)
        predicted_count = sum(1 for row in rows if row[2] == class_name)
        if class_name == "nothing":
            predicted_count += sum(1 for row in rows if row[2] == NO_HAND_LABEL)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report.append((class_name, precision, recall, f1, support))
        print(f"{class_name:8s} precision={precision:.2f} recall={recall:.2f} "
              f"f1={f1:.2f} n={support}")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        matrix, present, columns,
        f"{checkpoint_path.name} | accuracy {correct_total / total:.3f}",
        Path(f"{output_prefix}_macierz.png"),
    )
    with Path(f"{output_prefix}_macierz.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prawdziwa\\przewidziana"] + columns)
        for class_name, row in zip(present, matrix):
            writer.writerow([class_name] + row.tolist())
    with Path(f"{output_prefix}_raport.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["klasa", "precision", "recall", "f1", "n"])
        writer.writerows(
            [(name, f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", count)
             for name, precision, recall, f1, count in report]
        )
    with Path(f"{output_prefix}_predykcje.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["plik", "prawdziwa", "przewidziana", "pewnosc", "poprawnie"])
        writer.writerows(rows)
    result = {
        "model_id": model_id,
        "checkpoint": str(checkpoint_path),
        "data": str(data_dir),
        "skeleton": skeleton,
        "accuracy": correct_total / total,
        "samples": total,
        "output_prefix": str(output_prefix),
    }
    print(f"[evaluate] Zapisano {output_prefix}_macierz.png, _macierz.csv, "
          f"_raport.csv i _predykcje.csv")
    return result


def train_one(args: argparse.Namespace, model_id: str) -> dict[str, Any]:
    seed_everything(args.seed)
    spec, module = load_model_spec(model_id, args.models_root)
    roots = get_dataset_roots(
        spec,
        args.data_root,
        args.include_synthetic,
        not args.no_download,
        landmarker_model=args.landmarker_model,
        force_mediapipe=args.reprocess_mediapipe,
    )
    samples, classes = load_samples(roots, spec["input_kind"])
    train_ids, val_ids, test_ids = split_samples(samples, args.seed)
    if not train_ids or not val_ids or not test_ids:
        raise ValueError("Dataset za mały: train, validation i test muszą być niepuste.")

    train_tf = eval_tf = None
    if spec["input_kind"] == "image":
        train_tf, eval_tf = make_transforms(spec.get("normalization", "imagenet"), args.horizontal_flip)
        input_shape = (3, IMAGE_SIZE, IMAGE_SIZE)
    else:
        feature = np.load(samples[train_ids[0]].path, allow_pickle=False)
        if isinstance(feature, np.lib.npyio.NpzFile):
            key = next((name for name in ("coordinates", "landmarks", "features") if name in feature), feature.files[0])
            feature = feature[key]
        input_shape = tuple(np.asarray(feature).reshape(-1).shape)

    train_ds = ASLDataset(samples, train_ids, spec["input_kind"], train_tf)
    val_ds = ASLDataset(samples, val_ids, spec["input_kind"], eval_tf)
    test_ds = ASLDataset(samples, test_ids, spec["input_kind"], eval_tf)
    workers = min(args.workers, os.cpu_count() or 1)
    loader_args = {"batch_size": args.batch_size, "num_workers": workers,
                   "pin_memory": torch.cuda.is_available(), "persistent_workers": workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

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
    checkpoint_path = args.output_dir / model_id / "best_model.pth"
    metadata = {
        "model_id": model_id, "classes": classes, "image_size": IMAGE_SIZE,
        "input_kind": spec["input_kind"], "view": spec["view"],
        "normalization": spec.get("normalization"),
        "split": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "sources": {name: str(root) for name, root in roots}, "seed": args.seed,
    }
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    started = time.time()
    print(f"\n[{model_id}] device={device}, input={input_shape}, classes={len(classes)}")
    print(f"[{model_id}] train/val/test={len(train_ids)}/{len(val_ids)}/{len(test_ids)}; "
          f"sources={', '.join(name for name, _ in roots)}")

    for epoch in range(1, args.epochs + 1):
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
        if stale_epochs >= args.patience:
            print(f"[{model_id}] early stopping: {args.patience} epok bez poprawy.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    result = {
        "model_id": model_id, "best_epoch": best_epoch, "best_val_loss": best_loss,
        "test_loss": test_loss, "test_accuracy": test_acc,
        "train_samples": len(train_ids), "validation_samples": len(val_ids),
        "test_samples": len(test_ids), "checkpoint": str(checkpoint_path),
        "seconds": round(time.time() - started, 1),
    }
    metrics_path = checkpoint_path.parent / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"[{model_id}] best epoch={best_epoch}, test acc={test_acc:.4f}; {checkpoint_path}")
    if args.test_data is not None:
        output_prefix = args.test_out or (checkpoint_path.parent / "external_test")
        if args.command != "one" and args.test_out is not None:
            output_prefix = Path(f"{output_prefix}_{model_id}")
        evaluate_checkpoint(
            model_id=model_id,
            checkpoint_path=checkpoint_path,
            data_dir=args.test_data,
            models_root=args.models_root,
            data_root=args.data_root,
            output_prefix=output_prefix,
            image_size=args.test_size,
            skeleton=args.test_skeleton,
            hand_model=args.test_hand_model,
            num_hands=args.test_num_hands,
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wspólny trening modeli ASL: split 70/15/15.")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("one", help="Trenuj pojedynczy model.")
    one.add_argument("--model", choices=MODEL_IDS, required=True)
    group = commands.add_parser("group", help="Trenuj grupę 4, 4 albo 2 modeli.")
    group.add_argument("--group", choices=tuple(MODEL_GROUPS), required=True)
    all_command = commands.add_parser("all", help="Trenuj wszystkie 10 modeli.")
    evaluate = commands.add_parser(
        "evaluate",
        help="Oceń istniejący checkpoint na zewnętrznym katalogu testowym i zapisz raporty.",
    )
    evaluate.add_argument("--model", choices=MODEL_IDS, required=True,
                          help="ID modelu; wybiera architekturę przez jego model_spec.py.")
    evaluate.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint .pth do oceny.")
    evaluate.add_argument("--data", type=Path, required=True,
                          help="Katalog testowy z podfolderami klas, np. Test_Alphabet.")
    evaluate.add_argument("--size", type=int, default=IMAGE_SIZE,
                          help="Rozmiar wejścia (domyślnie 320).")
    evaluate.add_argument("--skeleton", action="store_true",
                          help="Wykrywaj dłoń przez MediaPipe i rysuj szkielet przed predykcją.")
    evaluate.add_argument("--hand-model", type=Path, default=None,
                          help="Plik hand_landmarker.task; domyślnie data/models/hand_landmarker.task.")
    evaluate.add_argument("--num-hands", type=int, default=1,
                          help="Maksymalna liczba wykrywanych dłoni (domyślnie 1).")
    evaluate.add_argument("--out", type=Path, default=Path("wyniki"),
                          help="Prefiks plików wynikowych (domyślnie ./wyniki).")
    evaluate.add_argument("--models-root", type=Path, default=Path("models"))
    evaluate.add_argument("--data-root", type=Path, default=Path("data"))

    training_commands = (one, group, all_command)
    for command in training_commands:
        command.add_argument("--data-root", type=Path, default=Path("data"))
        command.add_argument("--models-root", type=Path, default=Path("models"))
        command.add_argument("--output-dir", type=Path, default=Path("runs"))
        command.add_argument("--include-synthetic", action="store_true",
                             help="Dodaj zbiór asl-alphabet-synthetic.")
        command.add_argument("--no-download", action="store_true",
                             help="Nie pobieraj brakujących zbiorów przez KaggleHub.")
        command.add_argument("--landmarker-model", type=Path, default=None,
                             help="Ścieżka do hand_landmarker.task; domyślnie data/models/hand_landmarker.task.")
        command.add_argument("--reprocess-mediapipe", action="store_true",
                             help="Wymuś ponowne przygotowanie widoków MediaPipe.")
        command.add_argument("--test-data", type=Path, default=None,
                             help="Opcjonalny zewnętrzny zbiór testowy; jego podanie uruchamia raport testV2.")
        command.add_argument("--test-size", type=int, default=IMAGE_SIZE,
                             help="Rozmiar obrazów zewnętrznego testu (domyślnie 320).")
        command.add_argument("--test-skeleton", action="store_true",
                             help="Nałóż MediaPipe podczas zewnętrznego testu.")
        command.add_argument("--test-hand-model", type=Path, default=None,
                             help="Model MediaPipe dla testu; domyślnie data/models/hand_landmarker.task.")
        command.add_argument("--test-num-hands", type=int, default=1,
                             help="Liczba dłoni wykrywanych podczas testu (domyślnie 1).")
        command.add_argument("--test-out", type=Path, default=None,
                             help="Prefiks raportów testowych; domyślnie runs/<model>/external_test.")
        command.add_argument("--horizontal-flip", action="store_true",
                             help="Włącz odbicie poziome w augmentacji zdjęć.")
        command.add_argument("--epochs", type=int, default=EPOCHS)
        command.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
        command.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        command.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
        command.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
        command.add_argument("--seed", type=int, default=SEED)
        command.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    path_fields = ("data_root", "models_root", "output_dir", "landmarker_model",
                   "test_data", "test_hand_model", "test_out")
    for name in path_fields:
        if hasattr(args, name) and getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.command == "evaluate":
        args.checkpoint = args.checkpoint.expanduser().resolve()
        args.data = args.data.expanduser().resolve()
        args.out = args.out.expanduser().resolve()
        if args.hand_model is not None:
            args.hand_model = args.hand_model.expanduser().resolve()
        if args.size < 1 or args.num_hands < 1:
            parser.error("--size i --num-hands muszą być dodatnie.")
    elif args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("--epochs, --patience i --batch-size muszą być dodatnie.")
    if args.command != "evaluate" and args.test_data is not None:
        if args.test_size < 1 or args.test_num_hands < 1:
            parser.error("--test-size i --test-num-hands muszą być dodatnie.")
    return args


def main() -> int:
    args = parse_args()
    if args.command == "evaluate":
        result = evaluate_checkpoint(
            model_id=args.model,
            checkpoint_path=args.checkpoint,
            data_dir=args.data,
            models_root=args.models_root,
            data_root=args.data_root,
            output_prefix=args.out,
            image_size=args.size,
            skeleton=args.skeleton,
            hand_model=args.hand_model,
            num_hands=args.num_hands,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.command == "one":
        model_ids = [args.model]
    elif args.command == "group":
        model_ids = list(MODEL_GROUPS[args.group])
    else:
        model_ids = list(MODEL_IDS)
    results, failures = [], []
    for model_id in model_ids:
        try:
            results.append(train_one(args, model_id))
        except Exception as exc:
            failures.append((model_id, exc))
            print(f"[ERROR] {model_id}: {exc}", file=sys.stderr)
            if args.command == "one":
                raise
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if results:
        summary_path = args.output_dir / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"Podsumowanie: {summary_path}")
    if failures:
        print("Nieudane modele: " + ", ".join(model_id for model_id, _ in failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
