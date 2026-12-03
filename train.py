import os
import time
import csv
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import SpeechCommandsDataset
from models import RawAudioM11, DSCNN2D, count_parameters

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for waveforms, labels, _ in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(waveforms)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * waveforms.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for waveforms, labels, _ in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        outputs = model(waveforms)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * waveforms.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["m11", "dscnn"], required=True)
    parser.add_argument("--add_noise", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    # Tham số Ablation Study
    parser.add_argument("--feature_type", type=str, default="logmel", choices=["logmel", "mfcc"])
    parser.add_argument("--n_mels", type=int, default=64)
    parser.add_argument("--n_fft", type=int, default=512)
    parser.add_argument("--spec_aug", action="store_true")
    parser.add_argument("--first_kernel", type=int, default=80)
    parser.add_argument("--no_input_norm", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    train_set = SpeechCommandsDataset(subset="training", add_noise=args.add_noise)
    val_set = SpeechCommandsDataset(subset="validation", add_noise=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if args.model == "m11":
        model = RawAudioM11(first_kernel=args.first_kernel, use_input_norm=not args.no_input_norm)
    else:
        model = DSCNN2D(feature_type=args.feature_type, n_mels=args.n_mels, n_fft=args.n_fft, spec_aug=args.spec_aug)

    model = model.to(device)
    print(f"=== Thí nghiệm: {args.exp_name} | Device: {device} | Params: {count_parameters(model):,} ===")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    log_path = f"logs/{args.exp_name}_history.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_sec"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            scheduler.step()
            dt = time.time() - t0

            print(f"Epoch {epoch:02d}/{args.epochs:02d} [{dt:.1f}s] | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, dt])

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), f"checkpoints/{args.exp_name}_best.pt")

    print(f"Hoàn tất {args.exp_name}! Best Validation Accuracy: {best_val_acc*100:.2f}%\n")

if __name__ == "__main__":
    main()
