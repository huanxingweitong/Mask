# utils.py
import os
import time
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def load_model_state(model, path, device="cpu"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model

def plot_train_curves(history, out_dir="outputs"):
    """
    history: dict with keys 'train_loss','val_loss','train_acc','val_acc' (lists)
    """
    os.makedirs(out_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss'])+1)

    plt.figure()
    plt.plot(epochs, history['train_loss'], label='train_loss')
    plt.plot(epochs, history['val_loss'], label='val_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, history['train_acc'], label='train_acc')
    plt.plot(epochs, history['val_acc'], label='val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "acc_curve.png"))
    plt.close()

def evaluate_and_report(model, dataloader, device, idx_to_class=None, out_dir="outputs"):
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    y_true = []
    y_pred = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    # classification report
    labels_sorted = sorted(set(y_true))
    target_names = [idx_to_class[i] if idx_to_class else str(i) for i in labels_sorted]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("Classification Report:\n", report)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    fig, ax = plt.subplots(figsize=(6,6))
    disp.plot(ax=ax, cmap="Blues", values_format='d')
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    return report, cm
