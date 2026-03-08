# dataset.py
# 提供 get_dataloaders 函数，返回 train/val/test DataLoaders 与类映射

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 如果你想改尺寸，只需改 IMG_SIZE
IMG_SIZE = 224

# 映射：ImageFolder 会按字母顺序 map classes -> indices
# 我在 train 输出会打印实际 mapping，此处也给默认的可读映射
IDX_TO_CLASS = {0: "WithMask", 1: "WithoutMask"}

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

def get_dataloaders(data_dir="../dataset",
                    batch_size=32,
                    num_workers=4):
    """
    data_dir: 相对路径到项目根的 dataset 文件夹（默认 ../dataset）
              如果你从 src/ 运行脚本，../dataset 是正确的。
    返回: train_loader, val_loader, test_loader, dataset_sizes, class_to_idx
    """
    train_dir = os.path.join(data_dir, "Train")
    val_dir   = os.path.join(data_dir, "Validation")
    test_dir  = os.path.join(data_dir, "Test")

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(train=True))
    val_ds   = datasets.ImageFolder(val_dir, transform=get_transforms(train=False))
    test_ds  = datasets.ImageFolder(test_dir, transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    dataset_sizes = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    class_to_idx = train_ds.class_to_idx  # dict: class_name -> index

    # print mapping for clarity
    print("Class to idx mapping (from ImageFolder):", class_to_idx)
    inv = {v:k for k,v in class_to_idx.items()}
    print("Idx to class mapping:", inv)

    return train_loader, val_loader, test_loader, dataset_sizes, class_to_idx
