# train.py
import os
from pathlib import Path
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm

# Simple CNN model
class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                     # /2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                     # /4
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def build_transforms(img_size=32):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=8, translate=(0.06,0.06), scale=(0.9,1.1), shear=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])

def main(args):
    # expected structure:
    # args.data_dir/
    #   training_data/<CLASS>/*.png
    #   testing_data/<CLASS>/*.png   (we'll treat as val if needed)
    data_dir = Path(args.data_dir)
    train_root = data_dir / "training_data"
    val_root = data_dir / "testing_data"

    # For torchvision ImageFolder, top-level should be <root>/<class>/*.png
    # So training_data already fits.
    img_size = args.img_size
    train_tf = build_transforms(img_size)
    val_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])

    train_ds = datasets.ImageFolder(root=str(train_root), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_root), transform=val_tf)

    # Save label map
    labels = train_ds.classes
    with open(args.out_dir + "/labels.txt", "w") as f:
        for i,c in enumerate(labels):
            f.write(f"{i}\t{c}\n")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(n_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.5)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs+1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Train E{epoch}")
        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss/(pbar.n+1))
        scheduler.step()

        # validation
        model.eval()
        total = 0
        correct = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch} val_acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(args.out_dir, "best_model.pth")
            torch.save({'model_state_dict': model.state_dict(), 'labels': labels}, save_path)
            print("Saved best model:", save_path)

    print("Training finished. Best val acc:", best_val_acc)

if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--data_dir", default="data", help="Path to top-level data folder containing training_data/ and testing_data/")
    p.add_argument("--out_dir", default="output", help="Where to save models/labels")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img_size", type=int, default=32)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    main(args)
