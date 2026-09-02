import torch
from model import CropClassifier


def test_crop_classifier():
    num_bands = 10
    num_classes = 7
    max_seq_len = 64
    n_embed = 64
    num_heads = 4
    num_layers = 3
    dropout = 0.1
    batch_size = 8
    seq_len = 32

    model = CropClassifier(
        num_bands=num_bands,
        num_classes=num_classes,
        max_seq_len=max_seq_len,
        n_embed=n_embed,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.eval()

    x = torch.randn(batch_size, seq_len, num_bands)
    mask = torch.ones(batch_size, seq_len, dtype=torch.float32)
    mask[:, -4:] = 0.0

    with torch.no_grad():
        logits = model(x, mask)

    print(f"Input shape  : {x.shape}")
    print(f"Mask shape   : {mask.shape}")
    print(f"Output shape : {logits.shape}")
    assert logits.shape == (batch_size, num_classes), (
        f"Expected ({batch_size}, {num_classes}), got {logits.shape}"
    )
    print("All shape assertions passed.")


if __name__ == "__main__":
    test_crop_classifier()
