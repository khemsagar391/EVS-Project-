# GreenCover: woodland-cover estimation from aerial RGB imagery

Estimates the share of an aerial image covered by **woodland** (LandCover.ai class 2).
A from-scratch U-Net is compared with two visible-band index baselines, ExG and VARI.

**Scope.** This measures woodland only. Grass, shrubs and single trees outside woodland
are not reliably measured, because LandCover's background class mixes them with other
land types. Do not describe the output as total green cover.

## Layout

```
greencover/          library: model, data tiling/dataset, losses, indices, metrics, inference
prepare_data.py      raw scenes -> 512x512 PNG tiles + scene-level splits.json
train.py             U-Net training (train split), early stopping on val IoU
tune.py              threshold sweep on the VALIDATION split only -> configs/thresholds.json
evaluate.py          one-off TEST evaluation with bootstrap CIs and condition breakdown
aggregate.py         mean/std across seeds
app.py               Streamlit app (tiled inference, validated thresholds)
make_synthetic.py    fake raw data for testing the pipeline (NOT real data)
tests/               pytest suite, including an end-to-end smoke test
```

## Setup

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Data

Place raw LandCover.ai scenes as:

```
data/raw/images/<scene>.tif      RGB orthophoto
data/raw/masks/<scene>.tif       single-band class labels 0-4 (same size as image)
```

Scene names must match between the two folders. Splits are made by scene, so a scene
is never in more than one split.

## Commands (in order)

```
python prepare_data.py --raw data/raw --out data/tiles --seed 42
python train.py --tiles data/tiles --out runs/seed_42 --seed 42
python tune.py --run runs/seed_42 --tiles data/tiles --out configs/thresholds.json
python evaluate.py --run runs/seed_42 --tiles data/tiles --thresholds configs/thresholds.json --out results/seed_42
streamlit run app.py
```

For the final report, repeat `train.py` / `evaluate.py` for several seeds (e.g. 42, 1, 2),
then run `python aggregate.py --results results`. The `tune.py` step must use the
checkpoint from the same seed; use a separate `--out` per seed if the thresholds differ.

To test the pipeline without real data:

```
python make_synthetic.py --scenes 6
```

## Outputs

| File | Contents |
|---|---|
| `data/tiles/splits.json` | Scene names per split |
| `runs/seed_*/best.pt` | Best checkpoint by validation IoU (weights and config, no pickled code) |
| `runs/seed_*/history.csv`, `run_config.json` | Per-epoch metrics and run settings |
| `configs/thresholds.json` | Validation-selected thresholds and grid-edge warnings |
| `configs/thresholds_sweep.csv` | Full validation sweep |
| `results/seed_*/final_results.csv` | Test metrics with 95% bootstrap CIs (resampled by scene) |
| `results/seed_*/condition_breakdown.csv` | Metrics by brightness tercile and shadow proxy |
| `results/seed_*/scene_level.csv` | Cover estimate per scene |
| `results/aggregate.csv` | Mean and standard deviation across seeds |

## Method notes

- **Splits:** whole scenes, seeded, 70/15/15 by default. Test data is read only by `evaluate.py`.
- **Thresholds:** chosen on validation only. Each method is reported at two thresholds: the
  highest-IoU one and the lowest-cover-error one. Grids are wide; a warning is printed if the
  best value sits at a grid edge.
- **Metrics:** pixel IoU, F1, precision, recall, and pixel accuracy, plus per-tile and per-scene
  cover error. The 5 pp target is checked against the scene-level mean absolute error.
- **Baselines:** a constant "train mean" cover estimate, and an all-background pixel mask.
- **Condition breakdown:** tiles are grouped by mean brightness terciles (cut points from the
  test tiles, used for stratification only) and by a shadow proxy (at least 25% of pixels with
  luminance below 40). These are proxies, not labels.
- **Inference:** the app and `predict_probability` use 512 px tiles with 64 px overlap and
  Gaussian blending at native resolution. Evaluation scores full 512 px tiles directly.

## Limitations

- Trained from scratch with no pretrained encoder, so it needs enough labelled data.
- Trained on LandCover.ai imagery. Results may not transfer to other sensors, resolutions,
  seasons or regions without retraining.
- Scene-level CIs are unreliable with fewer than 5 test scenes; `evaluate.py` warns when this happens.
- ExG and VARI are fixed-threshold heuristics; they will misclassify shadows and non-vegetation green.
- The condition-breakdown proxies are simple and may not capture every imaging condition.
