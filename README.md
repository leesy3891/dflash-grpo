# GRPO for First-Rejection Position Prediction in Speculative Decoding

DFlash speculative decoding에서 target이 block(anchor + draft 15개)을 verify할 때, **첫 reject 위치 R을 target의 앞쪽
layer에서 미리 예측**하고 나머지 layer는 예측한 폭 K = R̂만큼만 verify하는 policy를 학습한다.

- Drafter–target 쌍(고정): Qwen3-8B (L = 36) + [`z-lab/Qwen3-8B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16),
  Qwen3.5-9B (L = 32, GDN 24 + attention 8) + [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash).
- 상태 s: target layer ℓ = ⌊L/10⌋ = 3의 출력 h_{k−1} (k = 1…15)과 draft x_k의 drafter 확신도(log p, entropy, top-1 − top-2 margin).
- 행동 r ∈ {1, …, 16}, 정답 R = τ + 1 (τ = accept된 draft 수, 16 = reject 없음), reward u(a, R) = 2^{−|a−R|}.
- 학습: CE 초기화 → CE를 보조 손실로 유지한 single-action GRPO (상태마다 π_old에서 G개 행동, group 정규화 advantage,
  PPO clip, π_ref = CE checkpoint에 대한 16개 행동 전체의 exact KL). 대조군: CE + expected reward (CE+ER), CE 연장.
- 런타임(`--mode policy`): 처음 ℓ개 layer는 `[B, 16]` 전체를 처리하고, layer ℓ 출력으로 K = argmax π를 골라 나머지
  L − ℓ개 layer는 row마다 앞 K개 입력만 packed로 verify한 뒤 일반 greedy verify 규칙으로 commit한다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `dflash/` | 런타임 라이브러리: continuous-batching 엔진(`batch.py`), split/packed verify(`verify_split.py`), policy cutter(`early_cut.py`), policy 네트워크·reward·GRPO 손실(`rejection_policy.py`), drafter 통계(`draft_stats.py`), sweep CLI(`batch_sweep.py`), 모델 쌍 정의(`arch/models.py`) |
| `train/collect/` | prompt set 고정(`sets`)과 full-verification trace 수집(`capture`) |
| `train/` | 학습 세트 추출(`extract_traces.py`), CE / CE+GRPO / CE+ER 학습(`train_policy.py`), grid·선택(`ce_grid.py`, `select_rl.py`, `grid_tables.py`), 실행 스크립트(`run_capture.sh`, `run_train.sh`, `run_pipeline.sh`) |
| `test/` | offline 예측 평가(`eval_offline.py`, `paired_seeds.py`), 시스템 실측(`run_system.sh`, `testset_prompts.py`, `pick.sh`), 결과 표(`system_tables.py`) |
| `test/unit/` | CPU 단위 테스트 |
| `inputs/` | LongBench Pro 8k 문서 manifest (`train.collect capture --prompt-manifest`의 기본값) |

실험 출력(trace, 학습 세트, checkpoint, 시스템 기록)은 저장소에 포함하지 않는다. 아래 명령은 모두 `$WORK`(기본 예:
`./work`, `.gitignore` 대상) 아래에 쓴다.

## 환경

측정 환경: Linux, Python 3.11, CUDA 12.9 (driver 565), NVIDIA RTX A6000 48 GB × 4.

```bash
git clone https://github.com/leesy3891/dflash-grpo.git && cd dflash-grpo
conda create -n dflash-grpo python=3.11 -y && conda activate dflash-grpo
pip install -r requirements.txt
# 선택: Qwen3.5-9B의 GDN short conv를 CUDA kernel로 (없으면 torch 구현으로 동작). 측정 기록은 이 kernel을 썼다.
pip install --no-build-isolation causal-conv1d==1.7.0
```

모델과 데이터는 Hugging Face Hub에서 받는다. GPQA(`Idavidrein/gpqa`)와 Gemma tokenizer는 gated이므로 먼저 각 페이지에서
접근을 승인받고 로그인한다.

```bash
hf auth login
for r in Qwen/Qwen3-8B z-lab/Qwen3-8B-DFlash-b16 Qwen/Qwen3.5-9B z-lab/Qwen3.5-9B-DFlash; do hf download "$r"; done
# (선택) 로컬 사본을 쓰려면 DFLASH_TARGET_DIR=<dir> (dir/Qwen3.5-9B 등이 있으면 hub id 대신 사용)
```

단위 테스트 (CPU, GPU 불필요):

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -p no:cacheprovider test/unit -q
```

## 재현 절차

전체 소요(A6000 × 4 기준): trace 수집 약 3.5시간, 학습 + offline 평가 8B 약 30분·9B 약 10분(카드 2장), 시스템 실측
mode·cell마다 11–32분(6 cell × 2 mode 약 3.5시간).

```bash
export WORK=$PWD/work
```

### 1. Prompt set 고정 (CPU)

LongBench Pro English 8k / 16k(`caskcsg/LongBench-Pro`), HumanEval(164), GPQA diamond(198)을 reasoning-on chat template으로
고정하고, 요청 단위로 test 20%를 나눈다. 모든 모델의 tokenizer가 처리할 수 있는 문서만 남기므로 **`--models` 기본값(4개
모델)을 그대로 둬야** 같은 요청 id와 split이 나온다(Qwen3.5-35B-A3B, Gemma-4 tokenizer도 이 단계에서 받는다).

```bash
for s in lbp8k lbp16k humaneval gpqa; do
  python -m train.collect sets --set $s --out $WORK/capture/$s
done
```

출력: `$WORK/capture/<set>/split.json`, `$WORK/capture/<set>/<model>/prompts.json`.

### 2. Full-verification trace 수집 (GPU 4장)

B = 1, eager full verify, greedy, natural EOS로 디코딩하면서 출력 토큰 100–498 중 짝수 위치 200개를 측정하고, 측정 block의
target hidden state(layer `STATE_LAYERS`)와 drafter 통계, τ를 저장한다. (모델, set) 8개 job을 카드 4장의 queue로 돌린다.

```bash
ROOT=$WORK/capture CARDS="0 1 2 3" bash train/run_capture.sh
# layer ablation(아래 6)까지 하려면: STATE_LAYERS=3,10,12 ROOT=... CARDS=... bash train/run_capture.sh
```

로그: `$WORK/capture/queue.log`, `$WORK/capture/logs/`. 중단되면 같은 명령으로 이어서 실행한다(`--resume`).

### 3. 학습 세트 추출 → 학습 → offline 평가 (모델마다 GPU 2장)

```bash
MODEL=qwen3-8b   CAP=$WORK/capture WORK=$WORK GPUS="0 1" PER_CARD=2 bash train/run_pipeline.sh
MODEL=qwen3.5-9b CAP=$WORK/capture WORK=$WORK GPUS="2 3"            bash train/run_pipeline.sh
```

`run_pipeline.sh`가 하는 일 (`$WORK/<model>_l3/`):

1. `extract_traces.py`: `data/` — `h_l3.npy`(bf16 [N, 15, H]), `draft.npy`, `R.npy`, split(test = 1단계 test 요청, 나머지의 15% = val)
2. `run_train.sh cegrid → ce → rlgrid → final` (`runs/`):
   - `cegrid`: CE 구조·정규화 grid, val NLL 최저 설정 선택(`runs/ce_grid/selected.args`)
   - `ce`: 선택한 설정으로 CE 초기화, seed 0–4
   - `rlgrid`: CE seed 0에서 GRPO G ∈ {8, 16} × λ ∈ {0.3, 1, 3, 10} × β ∈ {0, 0.01, 0.1}, CE+ER λ × β, CE 연장; val reward로 선택(`runs/rl_grid/selected.json`)
   - `final`: 선택한 설정의 seed 1–4
3. `eval_offline.py`: test split의 reward, accuracy, MAE, Early/LateError, NLL, ECE, token-layer proxy (5 seed 평균 ± 표준편차) → `offline/offline_test.md`, seed 짝 비교 `offline/paired_seeds.md`, grid 표 `selection/`
4. 시스템 실측용 seed-0 checkpoint → `policies/{ce,grpo,er}_s0.pt`

PER_CARD=2: 8B는 학습 job 하나가 feature 12.5 GB를 올리므로 48 GB 카드당 동시 2개로 제한한다.

### 4. 시스템 실측 (continuous batching)

1단계 test 요청 중 lbp8k 25 / humaneval 33 / gpqa 40 = 98 요청(B = 48은 재셔플 2회, 196 요청)을 admit scheduler로
처리한다. context 8k, 출력 상한 4096, natural EOS, block 16, CUDA graph auto. 같은 cell에서 **full-width DFlash를 먼저 돌리고**
policy 행을 같은 prompt 파일로 돌려 그 DFlash와 비교한다. 카드 배치: 8B는 4장(target 3 + drafter 전용 1), 9B는 B16·B32 3장,
B48 4장.

```bash
for B in 16 32 48; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 MODEL=qwen3-8b B=$B CAP=$WORK/capture OUT=$WORK/system \
    POLICY_GRPO=$WORK/qwen3-8b_l3/policies/grpo_s0.pt bash test/run_system.sh
  CUDA_VISIBLE_DEVICES=0,1,2,3 MODEL=qwen3.5-9b B=$B CAP=$WORK/capture OUT=$WORK/system \
    POLICY_GRPO=$WORK/qwen3.5-9b_l3/policies/grpo_s0.pt bash test/run_system.sh
done
```

- `POLICY_CE=… POLICY_ER=…`를 함께 주면 CE / CE+ER 행도 돈다(기본 MODES = dflash + 지정한 policy).
- `--dry-run`: 모델을 올리지 않고 각 mode의 `batch_sweep` 명령과 계획만 출력한다.
- 공유 서버에서는 `PICK=1`로 run마다 빈 카드를 기다린다(`test/pick.sh`).
- 기록: `$WORK/system/<model>/b<B>/<mode>/` (`summary.csv`, 요청별 latency/TTFT/TPOT, step별 폭·τ, 출력 토큰).

### 5. 결과 표

```bash
python test/system_tables.py $WORK/system/qwen3-8b   --out $WORK/results/qwen3-8b/system
python test/system_tables.py $WORK/system/qwen3.5-9b --out $WORK/results/qwen3.5-9b/system
```

B마다 mode별 decode tok/s와 DFlash 대비 배율, step ms, step당 확정 토큰, live 폭, token-layer 작업량, latency mean/p90,
TTFT, TPOT, K > R 비율(늦은 cut), cut-limited 비율, DFlash와 greedy 출력이 같은 요청 수를 `system.md` / `system.csv`로 쓴다.

### 6. (선택) Ablation

- Policy layer ℓ = ⌊L/3⌋ (8B 12, 9B 10): 2단계를 `STATE_LAYERS=3,10,12`로 수집한 뒤
  `LAYER=12`(8B) / `LAYER=10`(9B)로 `run_pipeline.sh`를 돌리고, 같은 시스템 root에 mode 이름만 달리해 추가한다
  (DFlash 재실행 없음):
  `MODES=policy-grpo-l12 POLICY_GRPO_L12=$WORK/qwen3-8b_l12/policies/grpo_s0.pt MODEL=qwen3-8b B=48 … bash test/run_system.sh`
- 입력 ablation(drafter 통계 제거 / drafter 통계만, layer 2·4·6): `DATA=… RUNS=… LAYER=… NUM_LAYERS=… bash train/run_train.sh ablate`
  (layer 2·4·6이 수집·추출된 학습 세트 필요).

## 기대 결과 (측정값, A6000 × 4)

CE+GRPO policy (ℓ = 3, seed 0) vs 같은 서버·같은 날의 full-width DFlash, decode tok/s (괄호: DFlash 대비):

| 모델 | B = 16 | B = 32 | B = 48 |
|---|---|---|---|
| Qwen3-8B DFlash | 427.2 | 454.7 | 476.4 |
| Qwen3-8B CE+GRPO | 470.6 (1.102) | 515.7 (1.134) | 580.4 (1.218) |
| Qwen3.5-9B DFlash | 726.3 | 839.8 | 861.6 |
| Qwen3.5-9B CE+GRPO | 878.7 (1.210) | 1036.4 (1.234) | 1104.1 (1.281) |

Offline (test split, 5 seed): CE+GRPO reward 8B 0.740 ± 0.002, 9B 0.651 ± 0.002. 학습 세트 block 수: 8B 101,864, 9B 47,797.

## 주의

- 절대 tok/s는 서버(GPU, driver, 동시 부하)에 따라 수 % 달라진다. 비교는 항상 같은 run 묶음의 DFlash 대비 배율로 한다
  (`run_system.sh`는 cell마다 DFlash를 같이 돌린다).
- Qwen3.5-9B는 GDN kernel(`flash-linear-attention`, `causal-conv1d` 유무)에 따라 bf16 수치가 달라져 τ와 block 수가 조금
  바뀐다(causal-conv1d 유무로 block 수 약 0.15% 차이). `requirements.txt`의 버전을 유지한다.
- Packed verify는 full-width verify와 bf16 연산 순서가 달라 greedy 출력이 일부 요청에서 갈라질 수 있다(`system.md`의
  outputs equal 열).
- 학습 job 하나가 feature를 GPU에 통째로 올린다(8B [N, 15, 4096] bf16 약 12.5 GB).

## License

[Z Lab DFlash](https://github.com/z-lab/dflash) 기반이며 [MIT 라이선스](LICENSE)를 따른다.
