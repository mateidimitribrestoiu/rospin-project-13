import os
import sys
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.dataset_loader import get_breizhcrops_dataloaders
from model import CropClassifier

NUM_BANDS = 13
NUM_CLASSES = 9
MAX_SEQ_LEN = 71
N_EMBED = 128
NUM_HEADS = 4
NUM_LAYERS = 3
DROPOUT = 0.1
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
EPOCHS = 30
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
BEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_best.pt")
LATEST_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "checkpoint_latest.pt")


def build_mask(x):
    return (x.abs().sum(dim=-1) != 0).float()


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        pbar = tqdm(loader, desc=desc, leave=False, unit="batch")
        for x_batch, y_batch, _ in pbar:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).long()
            mask = build_mask(x_batch).to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(x_batch, mask)
            loss = criterion(logits, y_batch)

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * x_batch.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == y_batch).sum().item()
            total += x_batch.size(0)

            pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss / total, correct / total


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint["epoch"] + 1, checkpoint["best_val_loss"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading BreizhCrops dataloaders...")
    train_loader, val_loader = get_breizhcrops_dataloaders(
        train_region="frh01",
        val_region="frh02",
        batch_size=BATCH_SIZE,
    )

    model = CropClassifier(
        num_bands=NUM_BANDS,
        num_classes=NUM_CLASSES,
        max_seq_len=MAX_SEQ_LEN,
        n_embed=N_EMBED,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch = 0
    best_val_loss = float("inf")

    if os.path.exists(LATEST_CHECKPOINT):
        print(f"Resuming from {LATEST_CHECKPOINT}")
        start_epoch, best_val_loss = load_checkpoint(LATEST_CHECKPOINT, model, optimizer)
        print(f"Resuming at epoch {start_epoch}, best val loss so far: {best_val_loss:.4f}")

    print(f"\nDataset sizes — train: {len(train_loader.dataset):,}  val: {len(val_loader.dataset):,}")
    print(f"Starting training for {EPOCHS} epochs...\n")
    for epoch in range(start_epoch, EPOCHS):
        desc_train = f"Epoch {epoch+1:02d}/{EPOCHS} [train]"
        desc_val   = f"Epoch {epoch+1:02d}/{EPOCHS} [val]  "
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, desc=desc_train)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, desc=desc_val)
        scheduler.step()

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint({"model_state": model.state_dict()}, BEST_CHECKPOINT)
            print(f"  -> New best model saved to {BEST_CHECKPOINT}")

        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
            },
            LATEST_CHECKPOINT,
        )

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Best model weights: {BEST_CHECKPOINT}")


if __name__ == "__main__":
    main()
