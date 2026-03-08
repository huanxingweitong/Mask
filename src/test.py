# test.py
# 用法:
# python test.py --model_path outputs/model_best.pth --arch resnet18

import argparse
import torch
from dataset import get_dataloaders
from model import get_model
from utils import evaluate_and_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../dataset")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--arch", default="resnet18", choices=["resnet18","simplecnn"])
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    _, _, test_loader, dataset_sizes, class_to_idx = get_dataloaders(data_dir=args.data_dir, batch_size=32)
    idx_to_class = {v:k for k,v in class_to_idx.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(name=args.arch, num_classes=len(class_to_idx), pretrained=args.pretrained, freeze_backbone=False)
    model = model.to(device)

    # load weights
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    print("Loaded model weights from", args.model_path)

    report, cm = evaluate_and_report(model, test_loader, device, idx_to_class=idx_to_class, out_dir="outputs")
    # also save text report
    with open("outputs/classification_report.txt", "w") as f:
        f.write(report)
    print("Saved classification report to outputs/classification_report.txt")

if __name__ == "__main__":
    main()
