"""Run one validation policy without reading other experiments."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from . import davis, mose
from .pipeline import Config, grouped_records, output_directory, write_json
from .spatial_dms import FULL_HISTORY_MODE, evaluate_spatial

from .exchange_gate import POLICIES

DEFAULT_METHOD = "three-frame-double-deviation"
METHODS = ("equal-quotas", "appearance-and-time", "native-sam3-dms", *POLICIES)


def settings(method):
    if method == "native-sam3-dms":
        return "native", {}
    opts = {"online_gap": True, "budget": "6K"}
    if method == "equal-quotas":
        opts["fixed_equal"] = True
    elif method != "appearance-and-time":
        opts["exchange_gate"] = method
    return FULL_HISTORY_MODE, opts


def prepare(dataset, root, manifest, configs):
    if dataset == "mosev2":
        mose.prepare(root, configs / "mosev2_val_frame_counts.tsv", manifest)
        return
    rows = [dict(dataset="davis", video_id=name, role="eval", object_id=i,
                 frames=list(map(str, frames)), initial_mask=str(prompt))
            for name, frames, prompt, ids in davis.davis(root.resolve()) for i in ids]
    if len(rows) != 61:
        raise ValueError("Expected 61 DAVIS validation objects")
    write_json(manifest, dict(root=str(root.resolve()), videos=rows))


def finish(dataset, root, out):
    run = out / "run"
    if not (run / "COMPLETED.json").is_file():
        raise ValueError("A completed prediction run is required")
    videos = list(grouped_records(out / "manifest.json", "eval"))
    if dataset == "mosev2":
        mose.package(run, videos, out / "submission.zip")
        return
    scores = davis.davis_scores(root.resolve(), run / "masks/davis")
    expected = {f"{v}_{r.object_id}" for (_, v), rs in videos for r in rs}
    if set(scores) != expected:
        raise ValueError("Scored DAVIS targets differ from the input manifest")
    write_json(out / "per_object.json", scores)
    counts = Counter(i.rsplit("_", 1)[0] for i in scores)
    for label, minimum in (("all", 1), ("multi", 2)):
        keys = [i for i in scores if counts[i.rsplit("_", 1)[0]] >= minimum]
        print(label, len(keys), {m: mean(scores[k][m] for k in keys) for m in ("J", "F", "J&F")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("davis", "mosev2"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam3.pt"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--finish-only", action="store_true")
    a = parser.parse_args()
    if a.finish_only:
        finish(a.dataset, a.root, a.output)
        return
    manifest = output_directory(a.output) / "manifest.json"
    prepare(a.dataset, a.root, manifest, a.configs)
    if a.prepare_only:
        return
    config = json.loads((a.configs / "sam3_dms.json").read_text())
    config["checkpoint"] = str(a.checkpoint.resolve())
    mode, options = settings(a.method)
    evaluate_spatial(manifest, Config(**config), mode, "eval", a.output / "run", **options)
    finish(a.dataset, a.root, a.output)


if __name__ == "__main__":
    main()
