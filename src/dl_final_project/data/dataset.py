from pathlib import Path
from typing import Callable, Literal

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .transforms import IMAGENET_MEAN, IMAGENET_STD, HEDJitter, RandomRot90

CLASSES = ["NC", "G3", "G4", "G5"]  # non-cancerous, Gleason grade 3/4/5

# "test" = the official train/test split; "val1".."val4" = patient-based CV folds
Partition = Literal["test", "val1", "val2", "val3", "val4"]


def _partition_dir(root: Path, partition: Partition) -> Path:
    if partition == "test":
        return root / "partition" / "Test"
    return root / "partition" / "Validation" / f"Val{partition[-1]}"


class SICAPv2Dataset(Dataset):
    """SICAPv2 prostate histology patches (512x512 @ 10X) with patch-level Gleason labels.

    Each item is ``(image, label)`` where ``label`` is an int in ``[0, 3]`` indexing ``CLASSES``.
    ``partition="test"`` uses the official train/test split; ``"val1"``..``"val4"`` select a
    patient-based cross-validation fold (its own Train.xlsx / Test.xlsx).
    """

    def __init__(
        self,
        root: str | Path,
        split: Literal["train", "test"] = "train",
        partition: Partition = "test",
        transform: Callable | None = None,
    ):
        self.root = Path(root).expanduser()
        self.transform = transform

        sheet = _partition_dir(self.root, partition) / f"{split.capitalize()}.xlsx"
        df = pd.read_excel(sheet)

        self.image_names: list[str] = df["image_name"].tolist()
        self.labels: list[int] = df[CLASSES].to_numpy().argmax(axis=1).tolist()
        self.cribriform: list[int] = df["G4C"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        name = self.image_names[idx]
        image = Image.open(self.root / "images" / name).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx]

    def class_counts(self) -> torch.Tensor:
        return torch.bincount(torch.tensor(self.labels), minlength=len(CLASSES))


def _slide_id(image_name: str) -> str:
    return image_name.split("_")[0]


class UnlabeledSICAPv2Dataset(Dataset):
    """All SICAPv2 patches usable for SSL pretraining under a given partition, without labels.

    Includes every patch in ``images/`` (also the ~6.7k patches not listed in any partition sheet)
    *except* those from patients in that partition's Test.xlsx, so pretraining never sees test
    patients. For ``partition="test"`` this is ~14.8k patches from 74 patients.
    """

    def __init__(self, root: str | Path, partition: Partition = "test", transform: Callable | None = None):
        self.root = Path(root).expanduser()
        self.transform = transform

        wsi = pd.read_excel(self.root / "wsi_labels.xlsx", dtype=str)
        patient_of = dict(zip(wsi["slide_id"], wsi["patient_id"]))
        test_names = pd.read_excel(_partition_dir(self.root, partition) / "Test.xlsx")["image_name"]
        test_patients = {patient_of[_slide_id(n)] for n in test_names}

        self.image_names = sorted(
            p.name for p in (self.root / "images").iterdir()
            if patient_of[_slide_id(p.name)] not in test_patients
        )

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        image = Image.open(self.root / "images" / self.image_names[idx]).convert("RGB")
        return self.transform(image) if self.transform is not None else image


def default_transforms(train: bool, size: int = 224) -> T.Compose:
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose([
            T.Resize(size),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            RandomRot90(),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
            T.ToTensor(),
            HEDJitter(sigma=0.03, p=0.5),
            normalize,
        ])
    return T.Compose([T.Resize(size), T.ToTensor(), normalize])


def load_dataset(
    dataset_folder: str | Path,
    split: Literal["train", "test"] = "train",
    partition: Partition = "test",
    transform: Callable | None = None,
    batch_size: int = 32,
    shuffle: bool | None = None,
    num_workers: int = 4,
) -> DataLoader:
    """Build a DataLoader from a SICAPv2 split.

    ``transform`` defaults to ``default_transforms(train=split == "train")``;
    ``shuffle`` defaults to True for the train split only.
    """
    is_train = split == "train"
    if transform is None:
        transform = default_transforms(train=is_train)
    dataset = SICAPv2Dataset(dataset_folder, split, partition, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
