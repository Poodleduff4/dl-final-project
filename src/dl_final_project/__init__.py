from dl_final_project.data import load_dataset


def main() -> None:
    root = "~/Documents/dl-final-project/SICAPv2/"
    train_loader = load_dataset(root, split="train")
    test_loader = load_dataset(root, split="test")
    print(f"train: {len(train_loader.dataset)} patches, test: {len(test_loader.dataset)} patches")

    images, labels = next(iter(train_loader))
    print(f"batch images {tuple(images.shape)}, labels {labels.tolist()}")
