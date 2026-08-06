import torch
import numpy as np
from torch.utils.data import DataLoader

from breizhcrops import BreizhCrops
try:
    from breizhcrops import collate_fn
except ImportError:
    def collate_fn(batch):
        x_list = [torch.tensor(b[0]) if not isinstance(b[0], torch.Tensor) else b[0] for b in batch]
        y_list = [b[1] for b in batch]
        ids = [b[2] for b in batch]

        x_padded = torch.nn.utils.rnn.pad_sequence(x_list, batch_first=True)
        y_tensor = torch.tensor(y_list, dtype=torch.long)
        return x_padded, y_tensor, ids


# --- OPCIUNEA A: (PyTorch / Deep Learning) ---
def get_breizhcrops_dataloaders(
    train_region="frh01",
    val_region="frh02",
    root="./data",
    batch_size=32,
    num_workers=0
):
    train_dataset = BreizhCrops(region=train_region, root=root)
    val_dataset = BreizhCrops(region=val_region, root=root)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers
    )

    return train_loader, val_loader


# --- OPTIUNEA B: (Scikit-Learn / Baseline Model) ---
def get_numpy_data_from_loader(dataloader, max_batches=5):
    """
    Extrage datele extrem de rapid direct din DataLoader-ul optimizat.
    """
    X_list = []
    y_list = []

    for i, (x_batch, y_batch, _) in enumerate(dataloader):
        if max_batches and i >= max_batches:
            break

        x_flat = x_batch.mean(dim=1).cpu().numpy()
        X_list.append(x_flat)
        y_list.append(y_batch.cpu().numpy())

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    return X, y


# --- Test script ---
if __name__ == "__main__":
    print("Pipeline Test")


    train_loader, val_loader = get_breizhcrops_dataloaders(batch_size=16)
    x_batch, y_batch, _ = next(iter(train_loader))

    print("\n[Opțiunea A - PyTorch]")
    print(f"   -> Batch Intrare (x): {x_batch.shape}")
    print(f"   -> Batch Etichete (y): {y_batch.shape}")


    X_train, y_train = get_numpy_data_from_loader(train_loader, max_batches=5)
    print("\n[Opțiunea B - NumPy/Scikit-learn]")
    print(f"   -> Matrice Intrare (X): {X_train.shape}")
    print(f"   -> Vector Etichete (y): {y_train.shape}")
