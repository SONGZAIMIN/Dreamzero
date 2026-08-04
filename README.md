# DreamZero SO100/INHA adaptation

한국어 전체 설치·학습·resume·추론 설명서는
[`docs/USER_GUIDE_KO.md`](docs/USER_GUIDE_KO.md)를 참고하세요.

Minimal training and inference code for adapting the official DreamZero AgiBot
checkpoint to the INHA first-frame + known-action robot video task.

This repository contains only project code. It does **not** contain competition
TRAIN/EVAL data, pretrained weights, fine-tuned checkpoints, generated videos,
submission CSV files, or the official submission kit.

## Confirmed action contract

SO100 actions retain their original six-value ordering and use TRAIN-only q01/q99
normalization:

```text
raw action 6D
-> clipped q01/q99 normalization to [-1, 1]
-> [normalized 6D | 26 exact zeros]
-> pretrained DreamZero action encoder
```

`max_action_dim=32` is treated as a fixed tensor width, not as a learned universal
32D semantic representation. There is no external `Linear(6, 32)` residual adapter.
The action MSE follows the upstream masked reduction: masked errors are averaged
over the full 32D width.

## Preserved temporal contract

```text
17 RGB frames = 1 condition + 16 future targets
16 known actions x 6 raw dimensions
5 causal VAE latent frames = 1 condition + 4 future
2 future blocks x 8 actions
submission video = condition + first 15 predicted future frames
```

## Data policy

Training, normalization statistics, validation, diagnostics, and model selection
must use the official TRAIN split only. EVAL is allowed only for final inference.
The official submission kit is intentionally not included or modified.

## Layout

- `src/dreamzero_inha/`: geometry, action normalization/padding, LoRA, native loss,
  temporal contract, TRAIN dataset, and video helpers.
- `scripts/train_pad_production.py`: corrected TRAIN-only production trainer.
- `scripts/generate_eval_submission.py`: inference using the same action preprocessing.
- `scripts/build_train_manifest.py`: TRAIN manifest/statistics preparation.
- `scripts/run_native_objective_smoke.py`: one TRAIN-only forward/backward validation.
- `tests/`: focused action, temporal, geometry, and data-policy tests.

The official DreamZero source checkout and `DreamZero-AgiBot` checkpoint must be
provided separately. The scripts expect the upstream `groot` package to be
importable in the active environment.

## One-command reproduction

Target platform: Linux, Python 3.11, CUDA 12.9, and an NVIDIA GPU with at least
about 60 GB of usable memory (80 GB recommended). The bootstrap pins official
DreamZero to commit `ab790c198fbce33503358efbbd4187ce9a89adf3` and downloads
`GEAR-Dreams/DreamZero-AgiBot`.

```bash
git clone https://github.com/SONGZAIMIN/Dreamzero.git
cd Dreamzero
cp reproduce.env.example reproduce.env
# Edit the absolute paths in reproduce.env once.
bash reproduce.sh all reproduce.env
```

`all` creates the conda environment, installs the pinned upstream and this
package, installs FlashAttention, downloads the base checkpoint, runs CPU tests,
builds TRAIN-only manifest/statistics, and starts the corrected 30K run. It
refuses to overwrite an existing upstream checkout or output directory.

To separate setup and training:

```bash
bash reproduce.sh setup reproduce.env
bash reproduce.sh train reproduce.env
```

After training, generate the 216 final videos with:

```bash
bash reproduce.sh infer reproduce.env \
  /absolute/path/to/step_030000.pt
```

See [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md) for the required TRAIN/EVAL
layout. The official submission kit remains a separate, final-only step.

## Tests

```bash
python -m pip install -e .
python -m pytest -q
```

Expected result for the included self-contained revision: `10 passed`.

## Corrected 30K training

Paths below are examples and must be replaced with local paths:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_pad_production.py \
  /path/to/DreamZero-AgiBot \
  --manifest /path/to/train_episode_manifest.json \
  --statistics /path/to/train_action_statistics.json \
  --train-root /path/to/train \
  --output-dir outputs/dreamzero_so100_officialpad_loss32_v1 \
  --report reports/dreamzero_so100_officialpad_loss32_v1.json \
  --steps 30000 \
  --lr 1e-4 \
  --warmup 50 \
  --weight-decay 0.01 \
  --grad-clip 1.0 \
  --seed 1140 \
  --num-workers 4 \
  --prefetch-factor 2 \
  --checkpoint-interval 250
```

Do not resume this corrected run from a checkpoint trained with the removed
residual adapter or the old `/6` action-loss reduction.
