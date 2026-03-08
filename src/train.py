# train.py
# Usage example (在 src/ 下运行):
# python train.py --model resnet18 --epochs 10 --batch_size 32 --lr 1e-3 --out outputs/model_resnet18.pth

import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders, IMG_SIZE
from model import get_model
from utils import save_model, plot_train_curves

def train_loop(model, dataloaders, dataset_sizes, device, criterion, optimizer, num_epochs, out_prefix):
    train_loader, val_loader = dataloaders
    best_val_acc = 0.0
    history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}

    for epoch in range(num_epochs):
        epoch_start = time.time()
        # train
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(1)
            running_corrects += torch.sum(preds == labels.data).item()

        epoch_loss = running_loss / dataset_sizes['train']
        epoch_acc  = running_corrects / dataset_sizes['train']

        # val
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                preds = outputs.argmax(1)
                val_corrects += torch.sum(preds == labels.data).item()

        val_loss = val_loss / dataset_sizes['val']
        val_acc  = val_corrects / dataset_sizes['val']

        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(epoch_acc)
        history['val_acc'].append(val_acc)

        elapsed = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"train_loss: {epoch_loss:.4f} train_acc: {epoch_acc:.4f} - "
              f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} - "
              f"time: {elapsed:.1f}s")

        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = out_prefix + "_best.pth"
            save_model(model, best_path)
            print(f"Saved best model to {best_path} (val_acc={best_val_acc:.4f})")

    # final save & curves
    final_path = out_prefix + "_final.pth"
    save_model(model, final_path)
    print(f"Saved final model to {final_path}")

    plot_train_curves(history, out_dir=os.path.dirname(out_prefix) or ".")
    return history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../dataset", help="data folder path")
    parser.add_argument("--model", default="resnet18", choices=["resnet18","simplecnn"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="outputs/model", help="output prefix (no ext)")
    parser.add_argument("--pretrained", action="store_true", help="use pretrained backbone (for resnet)")
    parser.add_argument("--freeze", action="store_true", help="freeze backbone params (for resnet)")
    args = parser.parse_args()

    train_loader, val_loader, test_loader, dataset_sizes, class_to_idx = get_dataloaders(data_dir=args.data_dir,
                                                                                         batch_size=args.batch_size)
    print("Dataset sizes:", dataset_sizes)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = get_model(name=args.model, num_classes=len(class_to_idx), pretrained=args.pretrained, freeze_backbone=args.freeze)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    # 只传入需要训练的参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)

    history = train_loop(model, (train_loader, val_loader), dataset_sizes, device, criterion, optimizer, args.epochs, args.out)

if __name__ == "__main__":
    main()
