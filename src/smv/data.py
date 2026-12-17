"""Explicit video manifests; no download, split inference or dataset mutation."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

ROLES = frozenset({'train', 'dev', 'eval'})


@dataclass(frozen=True)
class VideoRecord:
    dataset: str
    video_id: str
    role: str
    frames: tuple[Path, ...]
    masks: tuple[Path | None, ...]
    object_id: int

    @property
    def key(self) -> tuple[str, str]:
        return self.dataset, self.video_id

    @property
    def initial_mask(self) -> Path:
        if self.masks[0] is None:
            raise ValueError(f'{self.key}: first-frame prompt mask is missing')
        return self.masks[0]


def load_manifest(path: str | Path, role: str | None = None) -> list[VideoRecord]:
    """Read {root?, videos:[...]} or a list. Relative root is manifest-relative.

    Roles are checked over the entire manifest before optional role filtering.
    Each record is one target object beginning at its initial prompted frame.
    """
    path = Path(path).resolve()
    content = json.loads(path.read_text(encoding='utf-8'))
    if role is not None and role not in ROLES:
        raise ValueError(f'Unknown role: {role}')
    if isinstance(content, list):
        root, entries = path.parent, content
    elif isinstance(content, dict):
        root = Path(content.get('root', '.'))
        root = root if root.is_absolute() else path.parent / root
        entries = content['videos']
    else:
        raise ValueError('Manifest must be an object with videos or a list')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest contains no videos')

    def resolve(value: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError('Frame/mask paths must be nonempty strings')
        p = Path(value)
        return (p if p.is_absolute() else root / p).resolve()

    records, roles, seen = [], {}, set()
    for item in entries:
        dataset, video_id = item['dataset'], item['video_id']
        if not isinstance(dataset, str) or not dataset or not isinstance(video_id, str) or not video_id:
            raise ValueError('dataset and video_id must be nonempty strings')
        assigned = item.get('role', item.get('split'))
        if assigned not in ROLES or ('role' in item and 'split' in item and item['role'] != item['split']):
            raise ValueError(f'{dataset}/{video_id}: invalid/conflicting role')
        key = dataset, video_id
        if key in roles and roles[key] != assigned:
            raise ValueError(f'Video crosses role boundary: {key}')
        roles[key] = assigned
        object_id = item['object_id']
        if isinstance(object_id, bool) or not isinstance(object_id, int) or object_id <= 0:
            raise ValueError('object_id must be a positive integer label in indexed masks')
        identity = key + (object_id,)
        if identity in seen:
            raise ValueError(f'Duplicate object record: {identity}')
        seen.add(identity)
        frames = tuple(resolve(p) for p in item['frames'])
        if not frames or len(set(frames)) != len(frames):
            raise ValueError(f'{identity}: empty/repeated frames')
        mask_paths = item.get('masks', [None] * len(frames))
        if len(mask_paths) != len(frames):
            raise ValueError(f'{identity}: masks must align one-to-one with frames')
        masks = [None if p is None else resolve(p) for p in mask_paths]
        if item.get('initial_mask') is not None:
            initial = resolve(item['initial_mask'])
            if masks[0] is not None and masks[0] != initial:
                raise ValueError(f'{identity}: conflicting initial mask paths')
            masks[0] = initial
        if masks[0] is None:
            raise ValueError(f'{identity}: first-frame prompt mask required')
        for p in (*frames, *(p for p in masks if p is not None)):
            if not p.is_file():
                raise FileNotFoundError(p)
        records.append(VideoRecord(dataset, video_id, assigned, frames, tuple(masks), object_id))
    selected = [r for r in records if role is None or r.role == role]
    if not selected:
        raise ValueError(f'No records for role {role}')
    return selected


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert('RGB').copy()


def load_mask(path: str | Path, object_id: int) -> np.ndarray:
    """Read indexed labels (including paletted PNG), not an RGB visualization."""
    with Image.open(path) as image:
        labels = np.asarray(image)
    if labels.ndim != 2:
        raise ValueError(f'{path}: expected a single-channel indexed mask')
    return labels == object_id


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{number}: expected JSON object')
            yield row


def assert_disjoint_videos(left: set[tuple[str, str]], right: set[tuple[str, str]]) -> None:
    overlap = left & right
    if overlap:
        raise ValueError(f'Video split leakage: {sorted(overlap)[:5]}')
