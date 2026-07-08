import h5py
import random
from data.transforms import DataTransform
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np

"""
    image folder data

        knee_acc4_1.h5
        ├── attrs
        │   ├── annotations
        │   ├── max
        │   └── norm
        │
        ├── image_grappa
        │   └── shape=(23, 384, 384)
        ├── image_input
        │   └── shape=(23, 384, 384)
        └── image_label
            └── shape=(23, 384, 384)

        shape = (slice, height, weight)
"""

"""
    kspace folder data

        knee_acc4_1.h5
        ├── kspace : shape=(23, 15, 640, 368), dtype=complex64
        └── mask   : shape=(368,), dtype=float32

        shape = (slice, coil, height, weight)
"""

# input_key: "kspace"
# target_key: "image_label"
# train/val: forward=False
class SliceData(Dataset):
    def __init__(self, root, transform, input_key, target_key, forward=False):
        self.transform = transform
        self.input_key = input_key
        self.target_key = target_key
        self.forward = forward
        self.image_examples = []
        self.kspace_examples = []

        if not forward:
            image_files = list(Path(root / "image").iterdir())
            for fname in sorted(image_files):
                num_slices = self._get_metadata(fname)

                self.image_examples += [
                    # (Path("Data/train/image/knee_acc4_1.h5"), 0)
                    (fname, slice_ind) for slice_ind in range(num_slices)
                ]

        kspace_files = list(Path(root / "kspace").iterdir())
        for fname in sorted(kspace_files):
            num_slices = self._get_metadata(fname)

            self.kspace_examples += [
                # (Path("Data/train/kspace/knee_acc4_1.h5"), 0)
                (fname, slice_ind) for slice_ind in range(num_slices)
            ]


    def _get_metadata(self, fname):
        with h5py.File(fname, "r") as hf:
            if self.input_key in hf.keys():
                num_slices = hf[self.input_key].shape[0]
            elif self.target_key in hf.keys():
                num_slices = hf[self.target_key].shape[0]
        return num_slices

    def __len__(self):
        return len(self.kspace_examples)

    def __getitem__(self, i):
        if not self.forward:
            image_fname, _ = self.image_examples[i]
        kspace_fname, dataslice = self.kspace_examples[i]
        if not self.forward and image_fname.name != kspace_fname.name:
            raise ValueError(f"Image file {image_fname.name} does not match kspace file {kspace_fname.name}")

        with h5py.File(kspace_fname, "r") as hf:
            input = hf[self.input_key][dataslice]
            mask =  np.array(hf["mask"])
        if self.forward:
            target = -1
            attrs = -1
        else:
            with h5py.File(image_fname, "r") as hf:
                target = hf[self.target_key][dataslice]
                attrs = dict(hf.attrs)

        # mask의 차원을 (coil, H, W, 2)로 맞춰줌
        # 복소수 input에 mask 곱해준 후 실수부와 허수부 2개의 차원으로 나눔 (coil, H, W) -> (coil, H, W, 2)
        # train: target = image, maximum = attrs["max"]
        # eval: target, maximum = -1
        return self.transform(mask, input, target, attrs, kspace_fname.name, dataslice)

# max_key: "max"
def create_data_loaders(data_path, args, shuffle=False, isforward=False):
    # train/val
    if isforward == False:
        max_key_ = args.max_key
        target_key_ = args.target_key
    # eval
    else:
        max_key_ = -1
        target_key_ = -1

    # SliceData 객체 생성
    # image_examples, kspace_examples 생성
    data_storage = SliceData(
        root=data_path,
        transform=DataTransform(isforward, max_key_),
        input_key=args.input_key,
        target_key=target_key_,
        forward = isforward
    )

    # Data loading할 때 __getitem__ 호출
    data_loader = DataLoader(
        dataset=data_storage,
        batch_size=args.batch_size,
        shuffle=shuffle,
    )
    return data_loader



"""
전체 흐름:
create_data_loaders 호출 -> SliceData 객체 생성
-> data loading할 때 __getitem__ 호출 -> transform한 data 반환
"""
