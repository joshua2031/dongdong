# PromptMR+ (promptmr) — 이식/학습 노트

`hellopipu/PromptMR-plus`의 **PromptMR+ (promptmr_v2)**를 이 코드베이스에 이식하고, RTX 1080(8GB)
from-scratch 학습 recipe(AdamW · cosine+warmup · grad checkpoint/accum · MRAugment)를 붙였다.
채점 하니스(`recon_eval.py`, `utils/common/metrics.py`)는 불변.

## 추가/변경 파일
- **신규** `model/promptmr/` — `promptmr.py`(PromptMR+ 이식 + `PromptMRWrapper` 어댑터 + 빌더),
  `blocks.py`(CAB/PromptBlock/…/KspaceACSExtractor), `mri_ops.py`(sens_expand/reduce + fastmri 재사용),
  `__init__.py`(`add_model_args`/`build_model`).
- **신규** `data/mri_augment.py` — MRAugment(exp 스케줄 + 기하증강).
- **신규** `train_promptmr.sh` — 8GB 학습 config.
- 변경: `model/registry.py`(promptmr 등록), `data/load_data.py`·`data/transforms.py`(2.5D 인접슬라이스 +
  MRAugment 훅 + num_workers), `utils/learning/test_part.py`(`recon_slice` 인접 조립),
  `engine/trainer.py`(Adam→AdamW, augmentor.set_epoch), `train.py`(--weight-decay/--num-workers/--aug-*),
  `requirements.txt`(torchvision, einops).

## 실행
```bash
pip install -r requirements.txt      # torchvision, einops 신규
bash train_promptmr.sh               # -n promptmr_plus 로 ../result/promptmr_plus 에 저장
# 제출 채점: recon_eval.sh 의 -n 을 'promptmr_plus'로 바꿔 실행
```
`--model promptmr` + `--pmr-*` 플래그로 제어. 채점 시 `recon_slice`가 인접슬라이스를 자동 조립.

## 현재 config (train_promptmr.sh)
cascades 10 · adj 3 · **n_feat0 48** · n_history 0 · n_buffer 4(adaptive input on) ·
**sens_n_feat0 24** · 채널어텐션 off(no_use_ca) · per-coil sens · gradient checkpoint ·
AdamW(wd 1e-2) · lr 1e-4 cosine+warmup10/50 · **grad-clip 0.01**(gradient explosion 방지) · accum 2 ·
MRAugment exp(p_max 0.55, c 5, D 0).

> ⚠️ **메모리**: n_feat0 48 / sens 24는 공식 PromptMR+에 가까운 큰 설정이라 **8GB(1080)를 초과할 수 있음**.
> 반드시 메모리 probe 먼저 하고, OOM이면 `--pmr-n-feat0`를 40/36/32로, 또는 `--pmr-cascades`를 낮춰 맞출 것.

## Loss (채점식 정렬)
composite = full-SSIM(전경 마스크 가중, 채점식과 동일) + **bbox-SSIM(박스별 crop·단순평균·<7px skip = ssim_bbox 미분가능 복제)** + 작은 L1(bbox boost).
bbox 좌표(`boxes`)는 **학습 loss에만** 흐르고 모델은 추론 때 bbox를 보지 않음. 증강이 적용된 슬라이스는 bbox 항 자동 비활성.
`--bbox-ssim-weight`로 annotated 희소(~10%) 보정 위해 상향 가능(현재 1.0).

## 반드시 서버에서 확인 (VERIFY)
0. **kspace fully-sampled 여부** — MRAugment 전제. train `kspace/*.h5`에서 `mask.sum()<368`이고
   마스크 밖 컬럼에 신호가 있으면 정상. (undersample만이면 `--aug-on` 빼고 학습)
1. **메모리 probe & 최대화** — 몇 iter 돌려 `torch.cuda.max_memory_allocated()` 확인.
   여유 있으면 품질 우선순위로 키움: `--pmr-n-feat0`/`--pmr-cascades` → `--pmr-adj-slices`(3→5) →
   `--pmr-n-history`(0→2). OOM이면 역순 축소. 목표 peak ≈ 7GB.
2. **gradient explosion 감시** — 초기 몇 epoch `grad_norm`/loss가 튀지 않는지(clip 0.01 + warmup).
3. **MRAugment p(t)** — epoch에 따라 0→0.55로 증가하는지 로그로 확인.
4. **타이밍** — `recon_eval.sh`로 볼륨당 시간 60s 한도 여유 확인.

## 알아둘 점 / 의도적 단순화
- **채널어텐션 제거**(`no_use_ca`, 사용자 요청). `--pmr-use-ca`로 복원 가능(값싼 SE류라 1080에서도 OK).
- **rot90 비활성**(MRAugment) — 90° 회전은 H/W를 바꿔 고정 컬럼마스크(368)와 충돌. 나머지 증강은 shape 보존.
- **증강이 실제로 적용된 슬라이스는 bbox 항 비활성**(annotation 미변환). full-SSIM 항은 정상 학습.
  bbox 좌표 warp는 향후 개선.
- **단일 PromptMR+** (MoE 미적용). 안정화 후 acc4/acc8 cascade 스택 2개+공유 SME로 확장 가능
  (단일 가중치를 warm-start로 복제).
- **라이선스** — PromptMR+는 Rutgers 비상업 연구 라이선스. from-scratch 학습만 하고 사전학습 가중치 제출 금지.
  대회 규정이 외부 코드 허용하는지 확인.
- **버그 수정** — upstream `main`의 `PromptMRBlock.forward` `self.n_buffer`(미정의)를 `self.model.n_buffer`로 고침.
- 로컬 검증은 syntax(py_compile)만 수행(로컬에 torch 없음). 형상/런타임은 서버 스모크 런에서 확인.
