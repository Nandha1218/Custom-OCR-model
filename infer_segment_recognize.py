# infer_segment_recognize.py
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import argparse
import os

from collections import OrderedDict

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    labels = checkpoint.get('labels', None)
    # if saved without labels, load labels.txt separately
    n_classes = len(labels) if labels else None
    # Create model skeleton
    import torch.nn as nn
    class SimpleCNN(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d((1,1))
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(256, n_classes)
            )
        def forward(self,x):
            x=self.features(x)
            x=self.classifier(x)
            return x

    model = SimpleCNN(n_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, labels

def preprocess_for_model(pil_img, img_size=32):
    tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    return tf(pil_img).unsqueeze(0)  # batch 1

def segment_characters(image_path, debug=False):
    # returns list of bounding boxes (x,y,w,h) sorted left->right
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)
    # optional smoothing
    blur = cv2.GaussianBlur(img, (3,3), 0)
    _,th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # morphological operations to join broken strokes (tweak kernel size if needed)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]

    # filter very small boxes
    boxes = [b for b in boxes if b[2] > 3 and b[3] > 8]  # min width, min height
    # sort by x (left to right)
    boxes = sorted(boxes, key=lambda x: x[0])
    if debug:
        dbg = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for (x,y,w,h) in boxes:
            cv2.rectangle(dbg, (x,y), (x+w,y+h), (0,255,0), 1)
        cv2.imwrite("debug_segments.png", dbg)
    return boxes

def recognize_from_image(image_path, model, labels, device, img_size=32, debug=False):
    pil = Image.open(image_path).convert("RGB")
    boxes = segment_characters(image_path, debug=debug)
    results = []
    for (x,y,w,h) in boxes:
        crop = pil.crop((x,y,x+w,y+h)).convert("L")
        # optional: pad to maintain aspect ratio
        # create square background and paste resized char centered
        # but we will just resize
        inp = preprocess_for_model(crop, img_size=img_size).to(device)
        with torch.no_grad():
            out = model(inp)
            pred = out.argmax(dim=1).item()
        label = labels[pred] if labels else str(pred)
        results.append((x,label))
    # reconstruct string
    results = sorted(results, key=lambda x: x[0])
    text = "".join([r[1] for r in results])
    return text, results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="output/best_model.pth")
    ap.add_argument("--labels", default="output/labels.txt")
    ap.add_argument("--img_size", type=int, default=32)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load labels file
    labels = []
    if os.path.exists(args.labels):
        with open(args.labels, "r") as f:
            for line in f:
                idx, cls = line.strip().split("\t")
                labels.append(cls)
    model, model_labels = load_model(args.model, device)
    if not labels and model_labels:
        labels = model_labels

    text, boxes = recognize_from_image(args.image, model, labels, device, img_size=args.img_size, debug=args.debug)
    print("Recognized text:", text)
