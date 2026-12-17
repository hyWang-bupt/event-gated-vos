"""Joint online rollouts and telemetry. Scoring is a separate offline command."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .data import load_manifest


@dataclass(frozen=True)
class Config:
    checkpoint: str
    model_config: str
    backend: str = "sam3_dms"
    device: str = "cuda"
    precision: str = "float32"
    capacity: int = 6
    warmup_frames: int = 12
    quality: float = 0.8
    visibility: float = 0.5
    margin: float = 0.02

    def __post_init__(self):
        if self.backend != "sam3_dms":
            raise ValueError("Unknown model backend")
        if not 1 <= self.capacity <= 6 or self.warmup_frames < 2:
            raise ValueError("Use 1..6 slots per target and at least two warmup frames")
        if any(not 0 <= v <= 1 for v in (self.quality, self.visibility, self.margin)):
            raise ValueError("Thresholds and margin must be in [0,1]")


def output_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def grouped_records(manifest, role):
    videos = defaultdict(list)
    for record in load_manifest(manifest, role):
        videos[record.key].append(record)
    for key, records in sorted(videos.items()):
        records.sort(key=lambda record: record.object_id)
        first = records[0]
        if any(record.frames != first.frames or record.masks != first.masks for record in records):
            raise ValueError(f"{key}: all objects must share synchronized frames and indexed annotation paths")
        if any(record.object_id > 254 for record in records):
            raise ValueError(f"{key}: reserved label 255 and IDs above it are unsupported")
        if any(not valid_component(part) for part in key):
            raise ValueError(f"{key}: dataset and video ID must be single path components")
        if len({path.stem for path in first.frames}) != len(first.frames):
            raise ValueError(f"{key}: repeated frame names would overwrite masks")
        yield key, records


def valid_component(value):
    return value not in ("", ".", "..") and not any(c in value for c in "/\\:")


def input_records(videos):
    return [{"dataset": dataset, "video_id": video, "ids": [r.object_id for r in records],
             "frames": [str(p) for p in records[0].frames],
             "annotations": [str(p) if p is not None else None for p in records[0].masks]}
            for (dataset, video), records in videos]


def merge_predictions(predictions):
    # Background wins nonpositive logits; smaller IDs win positive ties.
    first = next(iter(predictions.values()))
    labels = np.zeros(first.logits.shape, dtype=np.uint8)
    best = np.zeros_like(first.logits)
    for object_id, prediction in predictions.items():
        if not np.isfinite(prediction.logits).all():
            raise ValueError("Model produced nonfinite mask logits")
        better = prediction.logits > best
        best[better] = prediction.logits[better]
        labels[better] = object_id
    return labels


def tensor_bytes(value, seen=None):
    """Logical tensor bytes, with deduplication of shared backing storage for telemetry."""
    if isinstance(value, dict):
        return sum(tensor_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item, seen) for item in value)
    if seen is None:
        return value.numel() * value.element_size()
    backing = value.untyped_storage()
    key = str(value.device), backing.data_ptr()
    if key in seen:
        return 0
    seen.add(key)
    return backing.nbytes()
