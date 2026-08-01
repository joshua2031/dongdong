import h5py
import torch
from data.transforms import DataTransform
from data.samplers import EpochRandomSampler
from torch.utils.data import Dataset, DataLoader, ConcatDataset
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
    def __init__(self, root, transform, input_key, target_key, forward=False,
                 num_adj_slices=1, acceleration='all'):
        self.transform = transform
        self.input_key = input_key
        self.target_key = target_key
        self.forward = forward
        # 2.5D: number of adjacent slices stacked on the coil axis (odd; 1 = single slice).
        # The center slice's target/annotations are used; volume boundaries clamp-replicate.
        assert num_adj_slices % 2 == 1, "num_adj_slices must be odd"
        self.num_adj_slices = num_adj_slices
        self.acceleration = acceleration
        self.image_examples = []
        self.kspace_examples = []

        def selected(path):
            return (
                path.is_file()
                and path.suffix == '.h5'
                and (self.acceleration == 'all' or self.acceleration in path.name)
            )

        image_files = []
        if not forward:
            image_files = [p for p in Path(root / "image").iterdir() if selected(p)]
            for fname in sorted(image_files):
                num_slices = self._get_metadata(fname)

                self.image_examples += [
                    # (Path("Data/train/image/knee_acc4_1.h5"), 0)
                    (fname, slice_ind) for slice_ind in range(num_slices)
                ]

        kspace_files = [p for p in Path(root / "kspace").iterdir() if selected(p)]
        for fname in sorted(kspace_files):
            num_slices = self._get_metadata(fname)

            self.kspace_examples += [
                # (Path("Data/train/kspace/knee_acc4_1.h5"), 0)
                (fname, slice_ind) for slice_ind in range(num_slices)
            ]

        if not kspace_files:
            raise FileNotFoundError(
                f"No {self.acceleration} k-space H5 files found under {root / 'kspace'}"
            )
        if not forward:
            image_names = {p.name for p in image_files}
            kspace_names = {p.name for p in kspace_files}
            if image_names != kspace_names:
                raise ValueError(
                    f"{root}: {self.acceleration} image/k-space filenames differ; "
                    f"image_only={sorted(image_names - kspace_names)}, "
                    f"kspace_only={sorted(kspace_names - image_names)}"
                )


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
            ds = hf[self.input_key]
            if self.num_adj_slices > 1:
                # stack [dataslice-half .. dataslice+half] on the coil axis, clamping
                # at volume boundaries (e.g. slice 0 with adj=3 -> [0,0,1]). Per-index
                # reads (not fancy indexing) so repeated/edge indices are allowed.
                num_slices = ds.shape[0]
                half = self.num_adj_slices // 2
                idxs = [min(max(dataslice + d, 0), num_slices - 1)
                        for d in range(-half, half + 1)]
                input = np.concatenate([ds[j] for j in idxs], axis=0)  # (adj*coil, H, W)
            else:
                input = ds[dataslice]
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
def create_data_loaders(data_path, args, shuffle=False, isforward=False, augmentor=None):
    # train/val
    if isforward == False:
        max_key_ = args.max_key
        target_key_ = args.target_key
    # eval
    else:
        max_key_ = -1
        target_key_ = -1

    # 2.5D adjacent slices only for PromptMR (VarNet stays single-slice).
    num_adj_slices = getattr(args, "pmr_adj_slices", 1) if getattr(args, "model", None) == "promptmr" else 1

    # SliceData 객체 생성 (image_examples, kspace_examples 생성).
    # data_path may be a single root or a list of roots (e.g. train + val for
    # --no-val); multiple roots are concatenated into one training set.
    roots = list(data_path) if isinstance(data_path, (list, tuple)) else [data_path]
    datasets = [
        SliceData(
            root=root,
            transform=DataTransform(isforward, max_key_, augmentor=augmentor, num_adj_slices=num_adj_slices),
            input_key=args.input_key,
            target_key=target_key_,
            forward=isforward,
            num_adj_slices=num_adj_slices,
            acceleration=getattr(args, "data_acceleration", "all"),
        )
        for root in roots
    ]
    data_storage = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    # Data loading할 때 __getitem__ 호출
    num_workers = int(getattr(args, "num_workers", 0))
    run_seed = getattr(args, "seed", 430)
    sampler = None
    if shuffle:
        if run_seed is None:
            run_seed = torch.initial_seed()
        sampler = EpochRandomSampler(data_storage, run_seed)
    loader_kwargs = dict(
        dataset=data_storage,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        # Keep worker creation from consuming the main/model RNG stream. Actual
        # augmentation is stateless per (seed, epoch, file, slice) below.
        worker_generator = torch.Generator()
        worker_generator.manual_seed(int(run_seed))
        loader_kwargs["generator"] = worker_generator
        # Seed any incidental worker-local NumPy use. MRAugment itself is reset
        # per sample from (run seed, epoch, filename, slice), so it does not rely
        # on worker lifetime or this stream for reproducibility.
        loader_kwargs["worker_init_fn"] = _seed_worker
    data_loader = DataLoader(**loader_kwargs)
    return data_loader


def _seed_worker(worker_id):
    import torch
    seed = torch.initial_seed() % (2 ** 32)  # torch gives each worker a distinct base seed
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    # Unwrap ConcatDataset (--no-val combines train+val) to reach the SliceData(s);
    # all share one augmentor object, so re-seeding the first found is enough.
    subsets = getattr(info.dataset, "datasets", [info.dataset])
    for sub in subsets:
        aug = getattr(getattr(sub, "transform", None), "augmentor", None)
        if aug is not None and getattr(aug, "pipeline", None) is not None:
            aug.pipeline.rng = np.random.RandomState(seed)
            break



"""
전체 흐름:
create_data_loaders 호출 -> SliceData 객체 생성
-> data loading할 때 __getitem__ 호출 -> transform한 data 반환
"""
