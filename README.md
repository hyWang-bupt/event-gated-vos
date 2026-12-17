# When to Share Memory Slots in Multi-Object Video Segmentation

**Haoyang Wang**

A fixed budget of eighteen records can give three targets six views each. In the example below, an occlusion changes which target needs the space. The tracker keeps eight views for the third person and four for the first. Each target reads only its own features.

<p align="center"><img src="figures/motivation.png" width="680" alt="Fixed and dynamic allocations at frame 36 of DAVIS india."></p>

## Method

![Tracking reliability, candidate valuation and memory transfer](figures/overview.png)

- **Protect recent views.** Each target keeps up to three recent records. The remaining three slots per object form a shared pool, with one flexible position reserved per target.
- **Open a short window.** An unreliable prediction after two stable frames opens a three-frame window. Two consecutive reliable predictions during a gap trigger a recovery window.
- **Compare both owners.** The [exchange rule](src/smv/exchange_gate.py) weights appearance novelty by tracking risk and doubles the value of the latest reliable reference. A transfer must change the projected next read and clear a margin of two standard deviations of the previous 16 candidate scores. The initial margin is 0.02 until four scores are available.

## Validation results

Scores are target-averaged J&F in points. MOSEv2 uses the official `J&F_new` metric. Reappearance covers 195 valid targets in the multi-object subset.

| Allocation policy | MOSEv2 all | MOSEv2 multi | Reappearance | DAVIS all | DAVIS multi |
|---|---:|---:|---:|---:|---:|
| Native SAM3-DMS | 59.50 | 63.66 | 45.42 | 91.58 | 89.96 |
| Equal quotas | 60.10 | 63.91 | 44.56 | 91.35 | 89.67 |
| Appearance and temporal coverage | 60.09 | 63.89 | 44.81 | 91.33 | 89.65 |
| Continuous competition, 2σ | 59.92 | 63.48 | 44.08 | — | — |
| **Three-frame event gate, 2σ** | **60.25** | **64.30** | **45.58** | **91.39** | **89.72** |

We selected the window and margin on MOSEv2 validation. Holding the margin and score rule fixed, the gate improves multi-object J&F by 0.82 points over continuous competition (paired 95% interval 0.15 to 1.64). Compared with appearance and temporal coverage, the difference is 0.41 (−0.28 to 1.10). These intervals are conditional on the selected configurations.

## Installation

Use Linux with a BF16-capable GPU. The example uses CUDA 12.6. Run commands from the repository root in the same shell.

```bash
conda create -n event-vos python=3.12 -y
conda activate event-vos
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/FudanCVL/SAM3_decoupled.git vendor/sam3-dms
git -C vendor/sam3-dms checkout 88475d9fc2b6267f8542710375dec92b40590353
git -C vendor/sam3-dms apply "$PWD/memory-reader.patch"
git clone https://github.com/davisvideochallenge/davis2017-evaluation.git vendor/davis2017-evaluation
python -m pip install -e vendor/sam3-dms -e . "setuptools<81" decord einops pycocotools pandas numba
export PYTHONPATH="$PWD/src:$PWD/vendor/sam3-dms:$PWD/vendor/davis2017-evaluation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

The [reader patch](memory-reader.patch) lets the tracker read every resident spatial record while keeping pointer selection unchanged. Obtain [SAM 3 weights](https://huggingface.co/facebook/sam3) through the upstream project. Place the file at `checkpoints/sam3.pt` or pass `--checkpoint PATH`.

## Run

**DAVIS 2017.** The [480p validation dataset](https://davischallenge.org/davis2017/code.html) should contain `ImageSets/2017/val.txt`, `JPEGImages/480p` and `Annotations/480p`. The first mask prompts each sequence. The DAVIS evaluator scores all 61 objects across 30 videos and the 48 objects in 17 multi-object videos.

```bash
smv davis data/DAVIS runs/davis-event-gated
smv davis data/DAVIS runs/davis-equal --method equal-quotas
smv davis data/DAVIS runs/davis-coverage --method appearance-and-time
```

**MOSEv2.** Download the validation split (`valid`) of [MOSEv2](https://arxiv.org/abs/2508.05630) from the benchmark's official release page and extract `valid.tar.gz` so that the directory contains `JPEGImages` and `Annotations`:

```text
data/MOSEv2/valid/
  JPEGImages/<video_id>/00000.jpg ...
  Annotations/<video_id>/00000.png   # indexed first-frame mask, one label per target
```

The runner checks the 433 video IDs and 66,526 frame names against `configs/mosev2_val_frame_counts.tsv`, and writes `submission.zip` (paletted PNGs at `VIDEO/FRAME.png`) for the official MOSEv2 validation evaluation service. MOSEv2 scores are not computed locally: submit `submission.zip` through that service, and per-object `J&F_new` and reappearance scores come back from it.

```bash
smv mosev2 data/MOSEv2/valid runs/mose-event-gated
smv mosev2 data/MOSEv2/valid runs/mose-continuous --method continuous-double-deviation
```

The default is the three-frame event gate with a 2σ margin. Use `smv --help` for all named comparisons. Each run needs a fresh output directory. Use `--prepare-only` to check inputs, or `--finish-only` to score or package an existing completed run.

Predictions are under `run/masks`. In `run/frames.jsonl`, match the admitted frame of a cross-object transfer to the receiving target's spatial reads on the next frame. The DAVIS run recorded 21 transfers, including one on a final frame. All 20 remaining views appeared in the next read.

## Resource use

Measured on one NVIDIA A800 with the three-frame event gate:

| Item | Value |
|---|---:|
| DAVIS 2017 validation, all 30 videos | 1,969 non-prompt frames in 208.48 s (9.44 FPS) |
| Peak allocated CUDA memory, DAVIS | 3.97 GiB |
| Peak logical automatic spatial storage, DAVIS | 37.97 MiB at the 30-slot cap (92.2% below native SAM3-DMS at 487.27 MiB) |
| MOSEv2 validation, 433 videos / 66,526 frames | about two hours at the DAVIS throughput (estimated) |

Peak memory includes weights, prompts, pointers and activations. Spatial storage counts logical tensor bytes only; the upstream tracker's own cache is much larger. Other allocation policies run within 0.2 GiB and 0.2 FPS of the gate on DAVIS.

## Acknowledgments

The tracker builds on [SAM3-DMS](https://github.com/FudanCVL/SAM3_decoupled) and [SAM 3](https://github.com/facebookresearch/sam3). The illustrations use frames from DAVIS 2017. The upstream projects provide the datasets, weights and third-party code.

## License

Released under the [MIT License](LICENSE). The upstream SAM 3, SAM3-DMS and DAVIS evaluation code keep their own licenses.
