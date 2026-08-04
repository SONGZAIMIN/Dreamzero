# DreamZero SO100/INHA 상세 사용 설명서

이 문서는 완전히 새로운 Linux GPU 서버에서 이 저장소를 받아 환경을
설치하고, TRAIN 전용 통계를 만든 뒤, corrected DreamZero를 30,000 step
학습하고 최종 EVAL 영상을 생성하는 전체 절차를 설명합니다.

## 1. 이 저장소가 제공하는 것

포함되는 항목:

- 원본 화면 전체를 보존하는 `640x480 -> 427x320 -> 512x320` 전처리
- 좌우 black zero padding (`42px / 43px`)
- TRAIN 전용 q01/q99 action normalization
- SO100 raw 6D action을 `[6D | exact zero 26D]`로 만드는 처리
- 공식 DreamZero 의미와 같은 masked action MSE의 32D mean
- 기존 DreamZero action encoder와 self-attention LoRA 학습
- 17 RGB frames / 16 actions temporal contract
- checkpoint 저장과 corrected checkpoint resume
- EVAL 216개 영상 생성
- 환경 설치와 실행 wrapper

포함되지 않는 항목:

- 대회 TRAIN/EVAL 데이터
- DreamZero-AgiBot pretrained checkpoint
- 학습된 checkpoint
- 생성 MP4와 제출 CSV
- 공식 submission kit

외부 데이터와 pretrained checkpoint를 Git에 넣지 않는 것은 용량과 대회
데이터 정책을 지키기 위한 의도적인 구성입니다.

## 2. 검증된 기준 버전

이 프로젝트는 다음 조합을 기준으로 검증했습니다.

```text
OS: Linux
Python: 3.11
PyTorch: 2.8.0+cu129
CUDA wheel: 12.9
FlashAttention: 2.8.3.post1
Official DreamZero commit:
  ab790c198fbce33503358efbbd4187ce9a89adf3
Pretrained checkpoint:
  GEAR-Dreams/DreamZero-AgiBot
```

GPU forward/backward 검사에서 약 52.4GB allocated, 53.7GB reserved를
사용했습니다. 최소 약 60GB의 사용 가능한 VRAM이 필요하고 80GB GPU를
권장합니다.

## 3. 새 서버에 미리 필요한 것

자동으로 설치하지 않는 시스템 구성:

1. NVIDIA GPU와 정상 동작하는 driver
2. `nvidia-smi`
3. Conda 또는 Miniconda
4. Git
5. 충분한 디스크 공간
6. 공식 대회 TRAIN/EVAL 데이터

권장 여유 공간:

```text
DreamZero-AgiBot checkpoint: 약 45GB
Conda 환경과 Python packages: 수십 GB 가능
TRAIN 데이터: 데이터셋 크기만큼 필요
30K checkpoints/output: 별도 여유 공간 필요
권장 총 여유 공간: 최소 150GB 이상
```

기본 확인:

```bash
nvidia-smi
conda --version
git --version
df -h
```

## 4. 저장소 받기

```bash
git clone https://github.com/SONGZAIMIN/Dreamzero.git
cd Dreamzero
```

특정 검증 commit을 고정하려면:

```bash
git checkout 7e65ae40c1aceaa39d8f264555eef6d1ef755cf7
```

## 5. 경로 설정

예제 환경 파일을 복사합니다.

```bash
cp reproduce.env.example reproduce.env
```

`reproduce.env`는 `.gitignore`에 포함되므로 개인 서버 경로가 Git에
올라가지 않습니다.

최소한 다음 세 경로를 수정합니다.

```bash
WORKSPACE_ROOT=/workspace/dreamzero-work
TRAIN_ROOT=/datasets/inha/train
EVAL_ROOT=/datasets/inha/eval
```

나머지는 `WORKSPACE_ROOT`에서 자동으로 파생됩니다.

```bash
UPSTREAM_DIR="$WORKSPACE_ROOT/dreamzero_upstream"
BASE_CHECKPOINT="$WORKSPACE_ROOT/checkpoints/DreamZero-AgiBot"
OUTPUT_DIR="$WORKSPACE_ROOT/outputs/dreamzero_so100_officialpad_loss32_v1"
REPORT_DIR="$WORKSPACE_ROOT/reports"
```

`/home/song/open/data/train`은 개발 서버에서 사용했던 예시일 뿐 고정 경로가
아닙니다. 원하는 절대경로를 사용할 수 있습니다.

### 경로 안전장치

TRAIN root의 경로 구성요소에 정확한 `eval` 또는 `test`가 있으면 학습
dataset이 거부합니다.

허용 예:

```text
/datasets/inha/train
/mnt/robot_training
/workspace/so100_train
```

거부 예:

```text
/datasets/eval
/datasets/test/train
```

## 6. TRAIN 데이터 구조

현재 입력은 LeRobot 형태를 기대합니다.

```text
$TRAIN_ROOT/
  dataset_A/
    meta/
      info.json
      episodes.jsonl
    data/
      ...
        episode_000000.parquet
    videos/
      ...
        episode_000000.mp4
  dataset_B/
    ...
```

필수 계약:

- `meta/info.json`이 존재해야 함
- native video FPS가 6이어야 함
- 포함할 video feature가 정확히 하나여야 함
- `episodes.jsonl`에 episode index, length가 있어야 함
- parquet에 `frame_index`, `action` column이 있어야 함
- 각 action은 유한한 6D 값이어야 함
- episode 길이는 최소 17 frames여야 함
- video와 parquet 경로 template은 `info.json`과 일치해야 함

더 자세한 구조는 `docs/DATA_LAYOUT.md`를 참고합니다.

## 7. EVAL 데이터 구조

```text
$EVAL_ROOT/
  images/
    sample_000000.png
    sample_000001.png
    ...
  actions/
    sample_000000.npy
    sample_000001.npy
    ...
```

각 action 배열 조건:

```text
dtype: float로 변환 가능
shape: (16, 6)
NaN/Inf: 없어야 함
```

EVAL은 최종 inference에서만 사용합니다. EVAL로 normalization 통계,
validation, adaptation, checkpoint 선택 또는 후보 영상 선택을 수행하면 안
됩니다.

## 8. 가장 간단한 원클릭 실행

경로 설정과 TRAIN 데이터 배치가 끝났다면:

```bash
bash reproduce.sh all reproduce.env
```

이 명령은 순서대로 다음을 수행합니다.

1. `dreamzero-inha` Python 3.11 conda 환경 생성
2. official DreamZero clone
3. upstream commit을 `ab790c1...`로 고정
4. official DreamZero 의존성 설치
5. 이 저장소를 editable package로 설치
6. FlashAttention 설치
7. DreamZero-AgiBot checkpoint 다운로드
8. GPU를 쓰지 않는 unit tests 실행
9. TRAIN manifest 생성
10. TRAIN split 전용 action statistics 생성
11. corrected 30K 학습 시작

설치 또는 다운로드만 먼저 하고 싶다면:

```bash
bash reproduce.sh setup reproduce.env
```

학습만 나중에 시작하려면:

```bash
bash reproduce.sh train reproduce.env
```

## 9. Hugging Face 인증

checkpoint가 public download로 열리지 않거나 서버 정책상 인증이 필요하면
setup 전에 로그인합니다.

```bash
conda activate dreamzero-inha
huggingface-cli login
```

비대화형 서버에서는 환경변수를 사용할 수도 있습니다.

```bash
export HF_TOKEN=본인의_토큰
bash reproduce.sh setup reproduce.env
```

토큰은 `reproduce.env`나 Git 저장소에 기록하지 않는 것을 권장합니다.

## 10. TRAIN manifest와 action 통계

wrapper는 다음 파일이 없을 때 자동 생성합니다.

```text
$REPORT_DIR/train_episode_manifest.json
$REPORT_DIR/train_action_statistics.json
```

수동 실행 명령:

```bash
conda run -n dreamzero-inha python scripts/build_train_manifest.py \
  --root /datasets/inha/train \
  --manifest /workspace/dreamzero-work/reports/train_episode_manifest.json \
  --statistics /workspace/dreamzero-work/reports/train_action_statistics.json \
  --seed dreamzero-inha-v0 \
  --val-percent 5
```

split은 sample ID와 seed의 SHA-256 hash로 결정되므로 재실행해도 동일합니다.
q01/q99/min/max/mean/std는 생성된 TRAIN split action만 사용합니다.

주의: TRAIN 데이터가 달라졌다면 과거 manifest/statistics를 재사용하지
마십시오. statistics에는 manifest SHA-256이 저장되고 dataset loader가 이를
검증합니다.

## 11. 영상 전처리

일반적인 `640x480` frame의 canonical 처리:

```text
원본 RGB 640x480 전체 사용
-> aspect-ratio preserving bilinear resize
-> 427x320
-> centered black horizontal padding
-> left 42px, right 43px
-> final model input 512x320
-> [0,255]에서 [-1,1] float tensor로 변환
```

적용 원칙:

- crop 없음
- top/bottom 제거 없음
- zoom augmentation 없음
- 모든 clip frame에 같은 deterministic geometry
- TRAIN condition/target과 inference condition이 같은 함수 사용

## 12. action 전처리

```text
raw SO100 action: (16, 6)
-> TRAIN q01/q99 범위로 clipping
-> 2 * (x - q01) / (q99 - q01) - 1
-> [-1,1]
-> model tensor (16, 32) 생성
-> first 6 = normalized real action
-> remaining 26 = exact zeros
-> pretrained DreamZero action encoder
```

외부 `Linear(6,32)` residual adapter는 없습니다. padded dimension은 학습
parameter가 아니며 항상 exact zero입니다.

action loss는 first 6 dimension만 mask로 남기지만 denominator는 전체 32D
width입니다. synthetic unit test의 결과는 `6/32 = 0.1875`입니다.

## 13. temporal 계약

```text
condition RGB: 1 frame
future target RGB: 16 frames
internal RGB: 17 frames
known raw actions: 16 x 6
model actions: 16 x 32
causal VAE latent frames: 5
condition latent: 1
future latents: 4
future blocks: 2
actions per future block: 8
```

submission 영상은 condition frame 1개와 예측 future의 앞 15개를 합쳐 총
16 frames로 저장합니다.

## 14. 30K 학습 설정

wrapper가 사용하는 고정 recipe:

```text
steps: 30000
physical batch: 1
gradient accumulation: 1
learning rate: 1e-4
warmup: 50
weight decay: 0.01
gradient clip: 1.0
LoRA rank/alpha: 4/4
LoRA targets: blocks 0..39 self_attn q/k/v/o
additional trainable module: pretrained action_encoder.W1
checkpoint interval: 250
seed: 1140
```

새 corrected run은 반드시 원본 DreamZero-AgiBot에서 시작합니다. residual
adapter와 과거 `/6` action loss를 사용한 checkpoint에서 resume하지 않습니다.

## 15. 출력과 checkpoint

기본 출력:

```text
$OUTPUT_DIR/
  checkpoints/
    step_000250.pt
    step_000500.pt
    ...
    step_030000.pt
```

새 checkpoint format:

```text
dreamzero_inha_pad_official_action_v2
```

checkpoint에는 다음 provenance가 포함됩니다.

- base checkpoint 절대경로
- manifest/statistics hash
- TRAIN-only data policy
- geometry version
- temporal configuration
- LoRA 설정
- action `[6 | zero 26]` layout
- optimizer/scheduler/RNG state

wrapper는 기존 `OUTPUT_DIR`이 있으면 덮어쓰지 않고 중단합니다. 새 실험은
새로운 `OUTPUT_DIR`을 사용하십시오.

## 16. 중단된 corrected run resume

`reproduce.sh train`은 새 run을 보호하기 위해 기존 output을 거부합니다.
resume은 다음처럼 명시적으로 실행합니다.

```bash
set -a
source reproduce.env
set +a

CUDA_VISIBLE_DEVICES=0 conda run -n "$DREAMZERO_ENV" \
  python scripts/train_pad_production.py "$BASE_CHECKPOINT" \
  --manifest "$REPORT_DIR/train_episode_manifest.json" \
  --statistics "$REPORT_DIR/train_action_statistics.json" \
  --train-root "$TRAIN_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --report "$REPORT_DIR/dreamzero_so100_officialpad_loss32_v1_resume.json" \
  --steps 30000 \
  --lr 1e-4 --warmup 50 --weight-decay 0.01 --grad-clip 1.0 \
  --seed 1140 --num-workers 4 --prefetch-factor 2 \
  --checkpoint-interval 250 \
  --resume "$OUTPUT_DIR/checkpoints/step_005000.pt"
```

resume 가능한 것은 동일 manifest/statistics/geometry/trainable key를 가진
corrected v2 checkpoint뿐입니다.

## 17. EVAL 영상 생성

30K checkpoint 예시:

```bash
bash reproduce.sh infer reproduce.env \
  "$OUTPUT_DIR/checkpoints/step_030000.pt"
```

기본 출력:

```text
${OUTPUT_DIR}_submission/
  inference_manifest.json
  videos/
    sample_000000.mp4
    ...
    sample_000215.mp4
```

영상 계약:

```text
count: 216
frames/video: 16
resolution: 512x320
fps: 6
codec: H.264/libx264
pixel format: yuv420p
frame selection: condition + predicted future[0:15]
```

`--steps`는 diffusion inference step 수이며 영상 frame 수가 아닙니다. 기본
값 16은 16 future frames를 의미하지 않습니다.

## 18. 제출 CSV 생성

이 저장소는 공식 submission kit을 포함하거나 수정하지 않습니다.

반드시 다음 순서를 지킵니다.

```text
참가자 inference만으로 216개 최종 MP4 생성
-> MP4 결과 확정
-> official submission kit을 수정 없이 실행
-> 제출 CSV 생성
```

submission kit의 모델, checkpoint, code 또는 실행 결과를 학습, inference,
후처리, 후보 선택에 사용하지 마십시오.

## 19. 자주 발생하는 오류

### `conda is required`

Miniconda를 설치하고 새 shell에서 `conda --version`을 확인합니다.

### FlashAttention build 실패

다음을 확인합니다.

```bash
nvidia-smi
nvcc --version
conda run -n dreamzero-inha python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

RAM 부족 시 `MAX_JOBS`를 줄입니다.

```bash
MAX_JOBS=2 bash reproduce.sh setup reproduce.env
```

### Hugging Face download 실패

```bash
export HF_TOKEN=본인의_토큰
bash reproduce.sh setup reproduce.env
```

proxy/firewall 환경이라면 Hugging Face 접속 정책도 확인합니다.

### `OUTPUT_DIR already exists`

덮어쓰기 방지 동작입니다. 새 실험이면 `reproduce.env`에서 새 output 이름을
지정하고, 중단된 corrected experiment라면 명시적 resume 명령을 사용합니다.

### `normalization manifest hash mismatch`

manifest와 statistics가 서로 다른 TRAIN snapshot에서 생성됐습니다. 두 파일을
함께 새로 생성해야 합니다.

### `training root rejected by EVAL firewall`

TRAIN root 경로에 `eval` 또는 `test` path component가 포함되어 있습니다.
실제 TRAIN 전용 경로로 분리하십시오.

### CUDA out of memory

검증 recipe는 physical batch 1, accumulation 1에서도 약 54GB를 사용했습니다.
60GB 미만 GPU에서는 안전한 실행이 보장되지 않습니다. 이번 재현에서 model
architecture, LoRA scope, resolution을 임의로 바꾸면 같은 실험이 아닙니다.

### 과거 checkpoint가 거부됨

의도된 동작입니다. 과거 residual adapter/old loss checkpoint는 corrected v2
run의 resume source가 아닙니다.

## 20. 재현 확인 체크리스트

학습 전:

- [ ] official upstream commit이 `ab790c1...`인가
- [ ] DreamZero-AgiBot `config.json`이 있는가
- [ ] TRAIN과 EVAL root가 분리됐는가
- [ ] TRAIN video FPS가 6인가
- [ ] raw action shape이 6D인가
- [ ] CPU unit tests가 통과했는가
- [ ] GPU VRAM과 disk가 충분한가

학습 시작 로그:

- [ ] `training source: TRAIN ONLY`
- [ ] `normalization source: TRAIN ONLY`
- [ ] `EVAL used for training: NO`
- [ ] RGB shape `(1,3,17,320,512)`
- [ ] raw action shape `(1,16,6)`
- [ ] model action width 32
- [ ] LoRA와 action encoder W1 gradient가 양수인가

추론/제출:

- [ ] corrected v2 checkpoint를 사용했는가
- [ ] TRAIN에서 만든 동일 q01/q99를 사용했는가
- [ ] 216개 MP4가 생성됐는가
- [ ] 각 영상이 16 frames, 512x320, 6 FPS인가
- [ ] 영상 확정 후 official submission kit만 실행했는가

## 21. 범위와 남은 위험

이 재현은 확인된 두 action P0 수정과 full-frame pad geometry를 고정합니다.
추가 camera-lock loss, optical flow loss, embodiment redesign, relative action,
action ordering 변경 또는 FFN LoRA는 포함하지 않습니다.

geometry와 action representation 불일치를 바로잡아도 zoom/pan 문제가 완전히
사라진다고 보장할 수는 없습니다. 결과는 TRAIN-only qualitative validation과
최종 leaderboard 제출로 별도 확인해야 합니다.
