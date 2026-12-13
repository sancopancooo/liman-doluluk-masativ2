import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# GÃ¶rsel stil ayarlarÄ±
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "MASATI")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

CLASS_NAMES = {
    0: "Bos (0 Gemi)",
    1: "Dusuk Yogunluk (1 Gemi)",
    2: "Yogun / Coklu (2+ Gemi)",
}


def parse_yolo_label(label_path: str):
    """YOLO formatindaki etiket dosyasindan bounding box listesini okur."""
    boxes = []
    if not os.path.exists(label_path):
        raise FileNotFoundError(label_path)
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5 or parts[0] != "0":
                raise ValueError(f"Geçersiz etiket: {label_path}")
            xc, yc, w, h = map(float, parts[1:])
            boxes.append((0, xc, yc, w, h))
    return boxes


def assign_occupancy_class(n_ships: int) -> int:
    if n_ships == 0:
        return 0
    elif n_ships == 1:
        return 1
    else:
        return 2


def compute_image_features(img_path: str) -> dict:
    """Klasik ML ve EDA icin temel renk, kontrast ve kenar ozniteliklerini cikarir."""
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        # Hizli hesaplama icin 128x128'e kucult
        im_small = im_rgb.resize((128, 128), Image.BILINEAR)
        arr = np.asarray(im_small, dtype=np.float32) / 255.0

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    # Basit gradyan (kenar yogunlugu)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_mean = float((gx.mean() + gy.mean()) / 2.0)
    edge_std = float((gx.std() + gy.std()) / 2.0)

    # Mavi/su orani ve parlak piksel orani (gemi/kopuk gostergesi)
    blue_dom = float(np.mean((b > r) & (b > g)))
    bright_ratio = float(np.mean(gray > 0.75))
    dark_ratio = float(np.mean(gray < 0.20))

    # 4x4 grid bolgesel istatistikler (uzamsal ozellik)
    grid_means = []
    grid_stds = []
    step = 32
    for i in range(0, 128, step):
        for j in range(0, 128, step):
            patch = gray[i : i + step, j : j + step]
            grid_means.append(float(patch.mean()))
            grid_stds.append(float(patch.std()))

    feat = {
        "width": w,
        "height": h,
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
        "r_std": float(r.std()),
        "g_std": float(g.std()),
        "b_std": float(b.std()),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "edge_mean": edge_mean,
        "edge_std": edge_std,
        "blue_dom_ratio": blue_dom,
        "bright_ratio": bright_ratio,
        "dark_ratio": dark_ratio,
        "max_grid_std": float(max(grid_stds)),
        "std_of_grid_means": float(np.std(grid_means)),
    }
    return feat


def build_metadata() -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(DATA_DIR, "output", split, "images")
        lbl_dir = os.path.join(DATA_DIR, "output", split, "labels")
        img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if not img_paths:
            raise FileNotFoundError(img_dir)
        for img_path in img_paths:
            fname = os.path.basename(img_path)
            stem = os.path.splitext(fname)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            boxes = parse_yolo_label(lbl_path)
            n_ships = len(boxes)
            occ_class = assign_occupancy_class(n_ships)
            avg_box_area = float(np.mean([b[3] * b[4] for b in boxes])) if boxes else 0.0
            feats = compute_image_features(img_path)
            rows.append(
                {
                    "filename": fname,
                    "prefix": fname[0].lower(),
                    "split": split,
                    "image_path": img_path,
                    "label_path": lbl_path,
                    "n_ships": n_ships,
                    "occupancy_class": occ_class,
                    "occupancy_label": CLASS_NAMES[occ_class],
                    "avg_box_area": avg_box_area,
                    **feats,
                }
            )
    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "dataset_metadata.csv")
    export = df.copy()
    for col in ["image_path", "label_path"]:
        export[col] = df[col].map(lambda p: os.path.relpath(p, BASE_DIR).replace(os.sep, "/"))
    export.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Metadata kaydedildi: {csv_path} (Toplam {len(df)} goruntu)")
    return df


def plot_class_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Split bazli sinif dagilimi
    order = [CLASS_NAMES[0], CLASS_NAMES[1], CLASS_NAMES[2]]
    sns.countplot(
        data=df,
        x="occupancy_label",
        hue="split",
        order=order,
        hue_order=["train", "val", "test"],
        ax=axes[0],
        palette="viridis",
    )
    axes[0].set_title("Doluluk Siniflarinin Train / Val / Test Dagilimi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Liman / Deniz Sahasi Doluluk Sinifi")
    axes[0].set_ylabel("Goruntu Sayisi")
    axes[0].tick_params(axis="x", rotation=12)
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=8, padding=2)

    # 2. Goruntu basina gemi sayisi histogrami (1+ gemi icin detay)
    ship_counts = df["n_ships"].value_counts().sort_index()
    ship_counts_clipped = df["n_ships"].clip(upper=10).value_counts().sort_index()
    labels = [str(k) if k < 10 else "10+" for k in ship_counts_clipped.index]
    axes[1].bar(labels, ship_counts_clipped.values, color="#2b6cb0", edgecolor="black", alpha=0.85)
    axes[1].set_title("Goruntu Basina Gemi Sayisi Dagilimi", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Goruntudeki Gemi Sayisi")
    axes[1].set_ylabel("Goruntu Sayisi")
    for idx, val in enumerate(ship_counts_clipped.values):
        axes[1].text(idx, val + 35, str(val), ha="center", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "01_sinif_dagilimi.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def plot_sample_images(df: pd.DataFrame):
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    rng = np.random.default_rng(42)

    for row_idx, cls_id in enumerate([0, 1, 2]):
        sub = df[df["occupancy_class"] == cls_id]
        sample_rows = sub.iloc[rng.choice(len(sub), size=4, replace=False)]
        for col_idx, (_, r) in enumerate(sample_rows.iterrows()):
            ax = axes[row_idx, col_idx]
            with Image.open(r["image_path"]) as im:
                im_draw = im.convert("RGB").copy()
                w, h = im_draw.size
                draw = ImageDraw.Draw(im_draw)
                boxes = parse_yolo_label(r["label_path"])
                for _, xc, yc, bw, bh in boxes:
                    x1 = (xc - bw / 2) * w
                    y1 = (yc - bh / 2) * h
                    x2 = (xc + bw / 2) * w
                    y2 = (yc + bh / 2) * h
                    draw.rectangle([x1, y1, x2, y2], outline="#ff2e63", width=3)
            ax.imshow(im_draw)
            ax.set_title(f"{r['filename']} ({r['n_ships']} gemi)", fontsize=9)
            ax.axis("off")
        axes[row_idx, 0].set_ylabel(CLASS_NAMES[cls_id], fontsize=10, fontweight="bold")

    fig.suptitle("MASATI-V2 Ornek Uydu Goruntuleri ve Etiketli Gemiler", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "02_ornek_goruntuler.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def plot_feature_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    order = [CLASS_NAMES[0], CLASS_NAMES[1], CLASS_NAMES[2]]

    sns.boxplot(data=df, x="occupancy_label", y="edge_mean", order=order, ax=axes[0], palette="Set2")
    axes[0].set_title("Kenar Yogunlugu (Gradyan) Dagilimi", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Ortalama Kenar Gradyani")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=df, x="occupancy_label", y="blue_dom_ratio", order=order, ax=axes[1], palette="Set2")
    axes[1].set_title("Mavi / Su Hakimiyeti Orani", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mavi Piksel Orani")
    axes[1].tick_params(axis="x", rotation=15)

    sns.boxplot(data=df, x="occupancy_label", y="bright_ratio", order=order, ax=axes[2], palette="Set2")
    axes[2].set_title("Parlak Piksel Orani (Gemi/Kopuk)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Parlak Piksel Orani (>0.75)")
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "03_renk_ve_doku_analizi.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


def plot_pca_kmeans(df: pd.DataFrame):
    feat_cols = [
        "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
        "gray_mean", "gray_std", "edge_mean", "edge_std",
        "blue_dom_ratio", "bright_ratio", "dark_ratio",
        "max_grid_std", "std_of_grid_means",
    ]
    X = StandardScaler().fit_transform(df[feat_cols].values)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for cls_id, color, label in [
        (0, "#4c72b0", CLASS_NAMES[0]),
        (1, "#55a868", CLASS_NAMES[1]),
        (2, "#c44e52", CLASS_NAMES[2]),
    ]:
        mask = df["occupancy_class"].values == cls_id
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=color, label=label, alpha=0.45, s=14)
    axes[0].set_title(
        f"PCA (2 Bilesen, Aciklanan Varyans: %{(pca.explained_variance_ratio_.sum()*100):.1f}) - Gercek Siniflar",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("PCA-1")
    axes[0].set_ylabel("PCA-2")
    axes[0].legend(fontsize=8)

    scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="tab10", alpha=0.45, s=14)
    axes[1].set_title("K-Means (k=3) Denetimsiz Kumeleme Kesfi", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("PCA-1")
    axes[1].set_ylabel("PCA-2")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "04_pca_kumeleme_kesif.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    df = build_metadata()
    print("\n--- Sinif Dagilimi ---")
    print(df["occupancy_label"].value_counts())
    print("\n--- Split x Sinif Capraz Tablo ---")
    print(pd.crosstab(df["split"], df["occupancy_label"]))
    print("\n--- Dosya Prefix Dagilimi ---")
    print(df["prefix"].value_counts())

    plot_class_distribution(df)
    plot_sample_images(df)
    plot_feature_distributions(df)
    plot_pca_kmeans(df)
    print("\nEDA tamamlandi!")
