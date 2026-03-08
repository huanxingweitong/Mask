# predict.py
# 使用：
# python predict.py --img_path ../dataset/Test/WithMask/xxx.jpg --model_path outputs/model_best.pth --arch resnet18

import argparse
import torch
from PIL import Image
from torchvision import transforms
from model import get_model
import matplotlib.pyplot as plt

IMG_SIZE = 224
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # create model
    model = get_model(name=args.arch, num_classes=2, pretrained=args.pretrained, freeze_backbone=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    img = Image.open(args.img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        pred = out.argmax(1).item()
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]

    # mapping (we print both names to be safe)
    # Common mapping used by dataset.ImageFolder in this project:
    idx_to_class = {0: "WithMask", 1: "WithoutMask"}
    label_name = idx_to_class.get(pred, str(pred))
    prob_str = f"{probs[pred]:.4f}"

    print(f"Predicted: {label_name} (class {pred}), confidence={prob_str}")
    plt.imshow(img)
    plt.title(f"{label_name} ({prob_str})")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
