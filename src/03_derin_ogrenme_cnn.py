import os
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CSV_PATH = os.path.join(OUT_DIR, "dataset_metadata.csv")
os.makedirs(MODELS_DIR, exist_ok=True)

SHORT_LABELS = ["Bos (0)", "Tek Gemi (1)", "Yogun (2+)"]
IMG_SIZE = 128
BATCH_SIZE = 64
SEED = 42


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


class MasatiDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["image_path"].tolist()
        self.labels = df["occupancy_class"].tolist()
        self.filenames = df["filename"].tolist()
        self.n_ships = df["n_ships"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], idx


class CustomPortCNN(nn.Module):
    """4 konvolusyon bloklu, BatchNorm ve Dropout iceren ozel CNN mimarisi."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            # Blok 1: 128 -> 64
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 2: 64 -> 32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 3: 32 -> 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Blok 4: 16 -> 8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256 * 2 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(num_classes=3, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(in_feats, num_classes),
    )
    return model


def train_and_eval(model, name, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, epochs, device, save_path):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            tr_correct += (preds == labels).sum().item()
            tr_total += imgs.size(0)

        train_loss = tr_loss / tr_total
        train_acc = tr_correct / tr_total

        # Validation
        model.eval()
        va_loss, va_preds, va_targets = 0.0, [], []
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                va_loss += loss.item() * imgs.size(0)
                va_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                va_targets.extend(labels.cpu().numpy())

        val_loss = va_loss / len(va_targets)
        val_acc = accuracy_score(va_targets, va_preds)
        val_f1 = f1_score(va_targets, va_preds, average="macro", zero_division=0)
        if scheduler is not None:
            scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, save_path)

        print(
            f"[{name}] Epoch {epoch:02d}/{epochs} | "
            f"TrLoss: {train_loss:.4f} TrAcc: {train_acc:.4f} | "
            f"VaLoss: {val_loss:.4f} VaAcc: {val_acc:.4f} VaF1: {val_f1:.4f}"
        )

    elapsed = time.time() - t0
    print(f"[{name}] Egitim suresi: {elapsed:.1f} sn | En iyi Val F1-Macro: {best_val_f1:.4f}")

    # Test degerlendirmesi (en iyi validation agirliklariyla)
    model.load_state_dict(best_weights)
    model.eval()
    test_preds, test_targets, test_indices, test_probs = [], [], [], []
    with torch.no_grad():
        for imgs, labels, idxs in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            test_probs.extend(probs)
            test_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            test_targets.extend(labels.numpy())
            test_indices.extend(idxs.numpy())

    test_preds = np.array(test_preds)
    test_targets = np.array(test_targets)
    test_probs = np.array(test_probs)
    test_indices = np.array(test_indices)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(test_targets, test_preds),
        "Precision_Macro": precision_score(test_targets, test_preds, average="macro", zero_division=0),
        "Recall_Macro": recall_score(test_targets, test_preds, average="macro", zero_division=0),
        "F1_Macro": f1_score(test_targets, test_preds, average="macro", zero_division=0),
        "F1_Weighted": f1_score(test_targets, test_preds, average="weighted", zero_division=0),
        "Val_F1_Macro": best_val_f1,
    }
    print(f"\n=== {name} Test Raporu ===")
    print(classification_report(test_targets, test_preds, target_names=SHORT_LABELS, zero_division=0))
    return history, metrics, test_targets, test_preds, test_probs, test_indices


def plot_training_curves(hist_cnn, hist_res):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for col, (hist, title) in enumerate([(hist_cnn, "Ozel CNN (Sifirdan)"), (hist_res, "ResNet18 (Transfer Learning)")]):
        ep = range(1, len(hist["train_loss"]) + 1)
        axes[0, col].plot(ep, hist["train_loss"], marker="o", label="Train Loss")
        axes[0, col].plot(ep, hist["val_loss"], marker="s", label="Validation Loss")
        axes[0, col].set_title(f"{title} - Loss Egrisi", fontsize=11, fontweight="bold")
        axes[0, col].set_xlabel("Epoch")
        axes[0, col].set_ylabel("CrossEntropy Loss")
        axes[0, col].legend()

        axes[1, col].plot(ep, hist["train_acc"], marker="o", label="Train Accuracy")
        axes[1, col].plot(ep, hist["val_acc"], marker="s", label="Validation Accuracy")
        axes[1, col].plot(ep, hist["val_f1"], marker="^", linestyle="--", label="Val F1-Macro")
        axes[1, col].set_title(f"{title} - Accuracy & F1 Egrisi", fontsize=11, fontweight="bold")
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_ylabel("Skor")
        axes[1, col].legend()

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "06_dl_egitim_egrileri.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def plot_confusion_matrices_and_comparison(y_true_cnn, y_pred_cnn, y_true_res, y_pred_res, all_results_df):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    cm1 = confusion_matrix(y_true_cnn, y_pred_cnn)
    sns.heatmap(cm1, annot=True, fmt="d", cmap="Blues", xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS, ax=axes[0])
    axes[0].set_title("Ozel CNN - Test Confusion Matrix", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Tahmin")
    axes[0].set_ylabel("Gercek")

    cm2 = confusion_matrix(y_true_res, y_pred_res)
    sns.heatmap(cm2, annot=True, fmt="d", cmap="Greens", xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS, ax=axes[1])
    axes[1].set_title("ResNet18 (TL) - Test Confusion Matrix", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Tahmin")
    axes[1].set_ylabel("Gercek")

    plot_df = all_results_df.melt(id_vars="Model", value_vars=["Accuracy", "F1_Macro", "F1_Weighted"], var_name="Metrik", value_name="Skor")
    sns.barplot(data=plot_df, x="Model", y="Skor", hue="Metrik", ax=axes[2], palette="viridis")
    axes[2].set_title("Tum Modeller (ML vs DL) Test Performansi", fontsize=11, fontweight="bold")
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis="x", rotation=22)
    axes[2].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "07_dl_confusion_ve_karsilastirma.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def plot_error_analysis(test_df, y_true, y_pred, probs, indices, model_name):
    mis_mask = y_true != y_pred
    mis_pos = np.where(mis_mask)[0]
    if len(mis_pos) == 0:
        print("Hic hata yok, hata analizi gorseli atlandi.")
        return

    # En yuksek guvenle yapilan hatalardan ornekler sec (en ogretici vakalar)
    confidences = probs[mis_pos, y_pred[mis_pos]]
    sorted_pos = mis_pos[np.argsort(-confidences)]
    selected = sorted_pos[:8]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for i, pos in enumerate(selected):
        ax = axes[i // 4, i % 4]
        row_idx = indices[pos]
        row = test_df.iloc[row_idx]
        with Image.open(row["image_path"]) as im:
            ax.imshow(im.convert("RGB"))
        true_lbl = SHORT_LABELS[y_true[pos]]
        pred_lbl = SHORT_LABELS[y_pred[pos]]
        conf = probs[pos, y_pred[pos]] * 100
        ax.set_title(
            f"{row['filename']} ({row['n_ships']} gemi)\nGercek: {true_lbl}\nTahmin: {pred_lbl} (%{conf:.1f})",
            fontsize=8.5,
            color="#b91c1c",
        )
        ax.axis("off")

    for j in range(len(selected), 8):
        axes[j // 4, j % 4].axis("off")

    fig.suptitle(f"Hata Analizi ({model_name}): Yuksek Guvenle Yanlis Tahmin Edilen Test Ornekleri", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "08_hata_analizi.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanilan cihaz: {device}")

    df = pd.read_csv(CSV_PATH)
    df["image_path"] = df["image_path"].map(lambda p: os.path.join(BASE_DIR, p))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Yumusatilmis ters frekans sinif agirliklari (sqrt)
    counts = train_df["occupancy_class"].value_counts().sort_index().values
    raw_weights = len(train_df) / (3.0 * counts)
    smooth_weights = np.sqrt(raw_weights)
    class_weights = torch.tensor(smooth_weights, dtype=torch.float32).to(device)
    print("Sinif agirliklari (sqrt dengeli):", smooth_weights.round(3))

    # 1. Ozel CNN icin [0, 1] donusumu + sadece Train'de Data Augmentation
    train_tf_cnn = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
    ])
    eval_tf_cnn = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    tr_loader_cnn = DataLoader(MasatiDataset(train_df, train_tf_cnn), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader_cnn = DataLoader(MasatiDataset(val_df, eval_tf_cnn), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    te_loader_cnn = DataLoader(MasatiDataset(test_df, eval_tf_cnn), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    cnn_model = CustomPortCNN(num_classes=3).to(device)
    crit_cnn = nn.CrossEntropyLoss(weight=class_weights)
    opt_cnn = torch.optim.AdamW(cnn_model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch_cnn = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_cnn, mode="min", factor=0.5, patience=2)

    hist_cnn, met_cnn, y_true_cnn, y_pred_cnn, probs_cnn, idx_cnn = train_and_eval(
        cnn_model,
        "Custom CNN",
        tr_loader_cnn,
        va_loader_cnn,
        te_loader_cnn,
        crit_cnn,
        opt_cnn,
        sch_cnn,
        epochs=12,
        device=device,
        save_path=os.path.join(MODELS_DIR, "best_custom_cnn.pt"),
    )

    # 2. ResNet18 (Transfer Learning) - ImageNet normalizasyonu
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    train_tf_res = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    eval_tf_res = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    tr_loader_res = DataLoader(MasatiDataset(train_df, train_tf_res), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader_res = DataLoader(MasatiDataset(val_df, eval_tf_res), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    te_loader_res = DataLoader(MasatiDataset(test_df, eval_tf_res), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    res_model = build_resnet18(num_classes=3).to(device)
    crit_res = nn.CrossEntropyLoss(weight=class_weights)
    opt_res = torch.optim.AdamW(res_model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch_res = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_res, mode="min", factor=0.5, patience=2)

    hist_res, met_res, y_true_res, y_pred_res, probs_res, idx_res = train_and_eval(
        res_model,
        "ResNet18 (TL)",
        tr_loader_res,
        va_loader_res,
        te_loader_res,
        crit_res,
        opt_res,
        sch_res,
        epochs=8,
        device=device,
        save_path=os.path.join(MODELS_DIR, "best_resnet18.pt"),
    )

    # Tum sonuclari birlestir ve kaydet
    ml_path = os.path.join(OUT_DIR, "ml_results.csv")
    if os.path.exists(ml_path):
        ml_df = pd.read_csv(ml_path)
        all_df = pd.concat([ml_df, pd.DataFrame([met_cnn, met_res])], ignore_index=True)
    else:
        all_df = pd.DataFrame([met_cnn, met_res])

    all_path = os.path.join(OUT_DIR, "all_models_comparison.csv")
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print("\n=== TUM MODELLER KARSILASTIRMASI ===")
    print(all_df.to_string(index=False))

    plot_training_curves(hist_cnn, hist_res)
    plot_confusion_matrices_and_comparison(y_true_cnn, y_pred_cnn, y_true_res, y_pred_res, all_df)

    # En iyi DL modeliyle hata analizi
    if met_res["Val_F1_Macro"] >= met_cnn["Val_F1_Macro"]:
        plot_error_analysis(test_df, y_true_res, y_pred_res, probs_res, idx_res, "ResNet18 (Transfer Learning)")
    else:
        plot_error_analysis(test_df, y_true_cnn, y_pred_cnn, probs_cnn, idx_cnn, "Custom CNN")


if __name__ == "__main__":
    main()
