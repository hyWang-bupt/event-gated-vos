"""Prepare and package runs on the official MOSEv2 validation split."""
from collections.abc import Mapping
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .pipeline import write_json

DATASET = "mosev2_val"
VIDEO_COUNT = 433
FRAME_COUNT = 66526


def prepare(root, frame_counts, output):
    root = Path(root).resolve()
    if not (root / "JPEGImages").is_dir() and (root / "valid").is_dir():
        root = root / "valid"
    images, annotations = root / "JPEGImages", root / "Annotations"
    if not images.is_dir() or not annotations.is_dir():
        raise ValueError(f"Expected JPEGImages and Annotations in {root}; extract valid.tar.gz first")
    count_rows = [line.split() for line in frame_counts.read_text(encoding="utf-8").splitlines()]
    counts = {video: int(count) for video, count in count_rows}
    video_ids = sorted(counts)
    expected = set(video_ids)
    if (len(video_ids) != VIDEO_COUNT or len(expected) != VIDEO_COUNT or len(count_rows) != VIDEO_COUNT
            or counts.keys() != expected or sum(counts.values()) != FRAME_COUNT):
        raise ValueError(f"Official validation lists must describe {VIDEO_COUNT} unique videos and {FRAME_COUNT} frames")
    mismatches = []
    for folder in (images, annotations):
        actual = {entry.name for entry in folder.iterdir() if entry.is_dir()}
        for label, difference in (("missing", expected - actual), ("extra", actual - expected)):
            if difference:
                mismatches.append(f"{folder.name} {label}: {', '.join(sorted(difference))}")
    if mismatches:
        raise ValueError("\n".join(mismatches))

    records = []
    for video in video_ids:
        files = [p for p in (images / video).iterdir()
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file()]
        frames = {p.stem: p for p in files}
        names = [f"{index:05d}" for index in range(counts[video])]
        if len(files) != len(names) or set(frames) != set(names):
            raise ValueError(f"{video}: frames differ from the official sample submission")
        prompt = annotations / video / f"{names[0]}.png"
        with Image.open(prompt) as mask, Image.open(frames[names[0]]) as image:
            labels = np.asarray(mask)
            if labels.ndim != 2 or image.size != mask.size:
                raise ValueError(f"{video}: first-frame annotation must be an indexed mask of the frame size")
            targets = [int(value) for value in np.unique(labels) if 0 < value < 255]
        if not targets:
            raise ValueError(f"{video}: first-frame annotation has no targets")
        paths = [frames[name].relative_to(root).as_posix() for name in names]
        for target in targets:
            records.append({"dataset": DATASET, "video_id": video, "role": "eval",
                            "frames": paths, "initial_mask": prompt.relative_to(root).as_posix(),
                            "object_id": target})
    manifest = {"root": str(root), "videos": records, "protocol": "MOSEv2 official validation"}
    if output.is_file() and read_json(output) != manifest:
        raise ValueError(f"Existing manifest differs: {output}; use a new run ID")
    if not output.is_file():
        write_json(output, manifest)
    print(f"Verified {len(video_ids)} videos, {sum(counts.values())} frames, {len(records)} targets")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def package(run, videos, destination):
    # The official sample uses paletted indexed PNGs at ZIP root: VIDEO/FRAME.png.
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        with ZipFile(staged, "w") as bundle:
            for (_, video), records in videos:
                with Image.open(records[0].initial_mask) as prompt:
                    palette = prompt.getpalette()
                    size = prompt.size
                if palette is None:
                    palette = [value for value in range(256) for _ in range(3)]
                source = run[video] if isinstance(run, Mapping) else run
                directory = source / "masks" / DATASET / video
                for frame in records[0].frames:
                    name = f"{frame.stem}.png"
                    with Image.open(directory / name) as image:
                        if image.size != size or image.mode not in {"L", "P"}:
                            raise ValueError(f"Invalid indexed output: {directory / name}")
                        image.load()
                        image.putpalette(palette)
                        payload = BytesIO()
                        image.save(payload, format="PNG")
                    bundle.writestr(f"{video}/{name}", payload.getvalue())
        staged.replace(destination)
