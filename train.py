import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from model import ContentModerationModel
from dataset import CombinedDataset
from loss import MILRankingLoss

BASE = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT = os.path.join(BASE, "checkpoint.pth")
BEST_MODEL = os.path.join(BASE, "best_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 16
BATCH_SIZE = 32
EPOCHS = 30
START_EPOCH = 0
LEARNING_RATE = 1e-4
NUM_CLASSES = 5

print(f"Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def train():
    dataset = CombinedDataset(seq_len=SEQ_LEN)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )

    model = ContentModerationModel(num_classes=NUM_CLASSES, seq_len=SEQ_LEN).to(DEVICE)

    # Load checkpoint if resuming
    if START_EPOCH > 0 and os.path.exists(CHECKPOINT):
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Resumed from checkpoint at epoch {START_EPOCH}")

    mil_loss = MILRankingLoss()
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Restore optimizer and scheduler if resuming
    if START_EPOCH > 0 and os.path.exists(CHECKPOINT):
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        best_val_loss = ckpt["best_val_loss"]
    else:
        best_val_loss = float("inf")

    for epoch in range(START_EPOCH, EPOCHS):

        # ── Training ────────────────────────────────────────────────────
        model.train()
        train_loss = 0

        for batch_idx, (frames, labels) in enumerate(train_loader):
            frames = frames.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            output = model(frames)
            output_mean = output.mean(dim=1)
            loss = ce_loss(output_mean, labels)

            # MIL loss
            safe_mask = labels == 0
            anom_mask = labels != 0
            if anom_mask.sum() > 0 and safe_mask.sum() > 0:
                anom_scores = output[anom_mask].max(dim=-1).values
                safe_scores = output[safe_mask].max(dim=-1).values
                min_len = min(len(anom_scores), len(safe_scores))
                loss += mil_loss(anom_scores[:min_len], safe_scores[:min_len])

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if batch_idx % 50 == 0:
                print(
                    f"Epoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}"
                )

        scheduler.step()

        # ── Validation ──────────────────────────────────────────────────
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for frames, labels in val_loader:
                frames = frames.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                output = model(frames).mean(dim=1)
                val_loss += ce_loss(output, labels).item()
                _, predicted = torch.max(output, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        accuracy = 100 * correct / total

        print(
            f"\nEpoch [{epoch+1}/{EPOCHS}] Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Val Acc: {accuracy:.2f}%\n"
        )

        # Save full checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
            },
            CHECKPOINT,
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), BEST_MODEL)
            print(f"  --> Saved best model at epoch {epoch+1}")


if __name__ == "__main__":
    train()
