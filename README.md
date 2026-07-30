## 1. 폴더 계층

### 폴더의 전체 구조
* `dongdong`, `Data`, `result` 폴더가 같은 parent 아래에 있으면 default argument를 활용할 수 있습니다.
* 본 실험 폴더는 `dongdong`입니다.
* `Data` 폴더는 MRI data 파일을 담고 있으며 아래에 상세 구조를 첨부하겠습니다.
* `result` 폴더는 학습한 모델의 weights을 기록하고 validation dataset의 reconstruction image를 저장하는데 활용되며, 아래에 상세 구조를 첨부하겠습니다.

### Data 폴더의 구조
![image](docs/fastmri_data_structure.png)
* train, val:
    * train, val 폴더는 각각 모델을 학습(train), 검증(validation)하는데 사용하며 각각 image, kspace 폴더로 나뉩니다.
    * 참가자들은 generalization과 representation의 trade-off를 고려하여 train, validation의 set을 자유로이 나눌 수 있습니다.
    * image와 kspace 폴더에 들어있는 파일의 형식은 다음과 같습니다: knee\_{mask 형식}\_{순번}.h5
    * ex) knee_acc4_10.h5, knee_acc8_3.h5
    * {mask 형식}은 "acc4", "acc8" 중 하나입니다.
    * train은 "acc4", "acc8" 각각 {순번} 1 ~ 85, val은 각각 1 ~ 15 입니다.

> phase1에서는 train, val 데이터만 제공됩니다. 성능 평가용 leaderboard 데이터셋은 추후 별도로 배포될 예정입니다.

### Annotation
* fastMRI+ knee 병변 bounding box는 각 image h5의 `attrs['annotations']`에 JSON으로 저장되어 있습니다.
* 형식: `{ "<slice>": [ {"x", "y", "width", "height", "label"}, ... ] }` (384 x 384 image 공간 기준, width·height가 16 초과인 박스만 포함)

### result 폴더의 구조
* result 폴더는 모델의 이름에 따라서 여러 폴더로 나뉠 수 있습니다.
* test_Unet (혹은 test_Varnet) 폴더는 아래 항목들로 구성되어 있습니다.
  * checkpoints - `model.pt`, `best_model.pt`의 정보가 있습니다. 모델의 weights 정보를 담고 있습니다.
  * reconstructions_val - validation dataset의 reconstruction을 저장합니다. knee\_{mask 형식}\_{순번}.h5 형식입니다. (```train.py``` 참고)
  * val_loss_log.npy - epoch별로 validation loss를 기록합니다. (```train.py``` 참고)

## 2. 폴더 정보

```bash
├── .gitignore
├── README.md
├── reconstruct.py
├── reconstruct.sh
├── requirements.txt
├── train.py
├── train.sh
├── common
│   ├── loss_function.py
│   ├── metrics.py
│   └── utils.py
├── data
│   ├── load_data.py
│   └── transforms.py
├── docs
│   └── fastmri_data_structure.png
├── engine
│   ├── reconstructor.py
│   └── trainer.py
├── fastmri/          # 모델들이 공유하는 최소 vendored fastMRI 연산
│   └── data
│       └── transforms.py
└── model
    ├── registry.py   # --model 값에 따라 모델 package 선택
    └── e2e_varnet
        ├── __init__.py  # E2E-VarNet 전용 CLI args/build_model
        ├── unet.py      # VarNet 내부 regularizer로 쓰이는 U-Net
        └── varnet.py    # E2E-VarNet + MoEVarNet 모델

../result
```

## 3. Before you start
* 본 baseline은 **MoE E2E-VarNet**입니다. undersampled kspace와 mask를 입력으로 받아 sensitivity map을 추정하고, acc4/acc8 expert cascade를 거쳐 복원 image를 출력합니다.
* `feature_varnet` 모델도 등록되어 있습니다. 논문의 공유 5x5 encoder/decoder와 feature-space cascade만 사용하며, Feature-Image VarNet의 image cascade와 block-wise attention은 포함하지 않습니다.
* phase1에서는 ```train.py```로 학습/검증을 진행합니다.
* ```train.py```
   * train/validation을 진행하고 학습한 model의 결과를 result 폴더에 저장합니다.
   * 가장 성능이 좋은 모델의 weights을 ```best_model.pt```으로 저장합니다.
   * 주요 hyperparameter (```train.sh```에서 조절):
      * ```--cascade``` : cascade 개수 (기본 1, 원논문 12). 클수록 성능↑·메모리/시간↑
      * ```--chans``` : cascade U-Net 채널 수 (기본 9, 원논문 18)
      * ```--sens_chans``` : sensitivity map U-Net 채널 수 (기본 4, 원논문 8)
      * ```--model``` : `e2e_varnet`. 이후 `promptmr_plus`, `fivarnet` 등을 `model/registry.py`에 추가해 같은 train/reconstruct를 재사용합니다.
      * ```--e2e-varnet-variant``` : `moe_varnet` 또는 `varnet`
      * ```--full-ssim-weight```, ```--bbox-ssim-weight```, ```--l1-weight``` : composite loss weight
      * ```--moe-acc-threshold``` : mask density로 acc4/acc8 expert를 나누는 threshold. 기본 6.0.
      * ```--use-checkpoint``` : cascade activation을 backward 때 재계산해 VRAM 사용량을 줄입니다.
      * ```--accum-steps``` : micro-batch gradient를 여러 step 누적합니다. `-b 1 --accum-steps 2`는 effective batch size 2처럼 동작합니다.
   * VarNet은 메모리 사용량이 크므로 GTX 1080에서는 `-b 1 --use-checkpoint --accum-steps 2`를 기본 실험으로 권장합니다.
* val 자가채점
   * ```common/metrics.py```의 ```ssim_full```, ```ssim_bbox```로 본인 validation reconstruction의 SSIM을 직접 계산할 수 있습니다. (annotation은 각 image h5의 ```attrs['annotations']```에 포함)
* ```reconstruct.py``` (leaderboard 데이터 배포 후 사용)
   * ```train.py```으로 학습한 ```best_model.pt```을 활용해 leaderboard dataset을 reconstruction하는 스크립트입니다.
   * phase1에서는 leaderboard 데이터가 제공되지 않으므로 아직 실행할 수 없습니다. 추후 leaderboard 데이터가 배포되면 그때 의미 있게 사용하시면 됩니다. (미리 코드 구조를 살펴보는 것은 자유입니다.)

## 4. 새 모델 추가 규칙
* `common/`, `data/`, `engine/`, `fastmri/`는 모델 간 공유 코드입니다.
* 새 모델은 `model/<model_name>/` 아래에 둡니다. 예: `model/promptmr_plus/`, `model/fivarnet/`.
* 각 모델 package의 `__init__.py`는 두 함수만 제공하면 됩니다.
  * `add_model_args(parser)`: 모델 전용 CLI 옵션 등록
  * `build_model(args)`: `torch.nn.Module` 생성
* `build_model(args)`가 반환하는 모델은 `forward(kspace, mask) -> reconstruction(B, H, W)` 인터페이스를 맞추면 됩니다.
* 새 모델을 추가한 뒤 `model/registry.py`의 `MODEL_MODULES`에 이름과 module path를 등록하면 기존 `train.py`, `reconstruct.py`, `engine/trainer.py`, `engine/reconstructor.py`를 그대로 재사용할 수 있습니다.
* 모델이 fastMRI 연산을 쓰면 루트의 `fastmri/` package를 공통으로 import하면 됩니다.

### Feature VarNet

```bash
bash train_feature_varnet.sh
```

기본 구성은 feature cascade 12개, persistent feature channel 32개, cascade U-Net base channel 32개, sensitivity U-Net channel 8개입니다. `--use-checkpoint`로 학습 시 cascade activation을 재계산하며, attention 모듈은 구현에 존재하지 않습니다.

## 5. How to set?
(python 3.12.9)
```bash
pip3 install -r requirements.txt
```

## 6. How to train?
```bash
python train.py
# 또는
sh train.sh
```
- validation할 때, reconstruction data를 ```result/reconstructions_val/```에 저장합니다.
- epoch 별로 validation dataset에 대한 loss를 기록합니다.
- sh train.sh를 사용하여도 같은 결과를 얻으실 수 있습니다. Hyperparameter를 쉽게 조작할 수 있습니다.
- **seed 고정**을 하여 이후에 Re-training하였을 때 **같은 결과가 나와야 합니다**.

## 7. How to reconstruct? (leaderboard 데이터 배포 후)
> phase1에서는 leaderboard 데이터가 제공되지 않으므로 이 단계는 아직 실행할 수 없습니다. leaderboard 데이터가 배포된 이후 아래 절차로 진행하시면 됩니다.

```bash
python reconstruct.py // sh reconstruct.sh
```
- leaderboard 평가를 위한 reconstruction data를 ```result/reconstructions_leaderboard```에 저장합니다.
- acc4 / acc8 각각의 reconstruction 시간과 총합을 함께 출력합니다.

## 8. What to submit!
- github repository(코드 실행 방법 readme에 상세 기록)
- loss 그래프 혹은 기록
- 모델 weight file
- 모델 설명 ppt
