

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
from breizhcrops import BreizhCrops

sns.set_theme(style="whitegrid")

dataset = BreizhCrops(region="frh01", root="./data")

print("\n==================================================")
print("📚 MAPPING-UL CLASELOR (ID -> Cultură)")
print("==================================================")
df_mapping = pd.DataFrame(list(dataset.mapping.items()), columns=["ID Clasă", "Nume Cultură"])
print(df_mapping.to_string(index=False))


if hasattr(dataset, "index") and "classid" in dataset.index.columns:
    class_ids = dataset.index["classid"].values
elif hasattr(dataset, "df") and "classid" in dataset.df.columns:
    class_ids = dataset.df["classid"].values
else:
    sample_size = min(500, len(dataset))
    class_ids = [dataset[i][1] for i in range(sample_size)]

mapping = dataset.mapping if hasattr(dataset, "mapping") else {}
class_names = [mapping.get(int(cid) if isinstance(cid, torch.Tensor) else cid, f"Clasa {cid}") for cid in class_ids]

df_classes = pd.DataFrame({"Crop Type": class_names})

plt.figure(figsize=(12, 5))
ax = sns.countplot(
    data=df_classes,
    x="Crop Type",
    order=df_classes["Crop Type"].value_counts().index,
    palette="viridis",
    hue="Crop Type",
    legend=False
)

plt.title("EDA 1: Distribuția Parcelelor pe Tipuri de Culturi (Regiunea FRH01)", fontsize=14, fontweight='bold')
plt.xlabel("Tip Cultură", fontsize=12)
plt.ylabel("Număr Parcele", fontsize=12)
plt.xticks(rotation=45, ha="right")

for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(
            f'{int(p.get_height())}',
            (p.get_x() + p.get_width() / 2., p.get_height()),
            ha='center', va='center',
            xytext=(0, 5), textcoords='offset points',
            fontsize=10
        )

plt.tight_layout()
plt.show()


x_sample, y_sample, _ = dataset[0]

if isinstance(y_sample, torch.Tensor):
    y_idx = y_sample.item()
else:
    y_idx = int(y_sample)

crop_label = mapping.get(y_idx, f"Clasa {y_idx}")

if not isinstance(x_sample, np.ndarray):
    x_sample = x_sample.numpy()

plt.figure(figsize=(12, 5))

time_steps = range(len(x_sample))
plt.plot(time_steps, x_sample[:, 2], label="Banda B4 (Red)", color="red", linewidth=2)
plt.plot(time_steps, x_sample[:, 6], label="Banda B8 (NIR - Vegetație)", color="green", linewidth=2)
plt.plot(time_steps, x_sample[:, 10], label="Banda B11 (SWIR)", color="brown", linewidth=2)

plt.title(f"EDA 2: Evoluția Spectrală în Timp pentru o Parcelă de '{str(crop_label).upper()}'", fontsize=14, fontweight='bold')
plt.xlabel("Pas Temporal (Zile de Observare Satelit)", fontsize=12)
plt.ylabel("Reflectanță Spectrală", fontsize=12)
plt.legend(loc="upper right", fontsize=11)

plt.tight_layout()
plt.show()