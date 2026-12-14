"""Classify one image:  python predict.py path/to/image.jpg"""
import argparse

import torch
from PIL import Image

from data import eval_transform
from model import EuroSATCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--checkpoint", default="outputs/best_model.pt")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = EuroSATCNN(len(ckpt["classes"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    image = Image.open(args.image).convert("RGB")
    x = eval_transform(ckpt["mean"], ckpt["std"])(image).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]

    for prob, i in zip(*probs.topk(3)):
        print(f"{ckpt['classes'][i]:<22} {prob:.1%}")


if __name__ == "__main__":
    main()
