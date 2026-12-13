"""Kayıtlı ağırlıkları indirme veya eğitim yapmadan doğrula."""
from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from torchvision import transforms

dl = import_module("03_derin_ogrenme_cnn")
root = Path(dl.BASE_DIR)


@torch.inference_mode()
def evaluate():
    df = pd.read_csv(dl.CSV_PATH)
    df["image_path"] = df.image_path.map(lambda p: str(root / p))
    results = pd.read_csv(root / "outputs/all_models_comparison.csv").set_index("Model")
    predictions = {}
    for name, filename, model in [
        ("Custom CNN", "best_custom_cnn.pt", dl.CustomPortCNN()),
        ("ResNet18 (TL)", "best_resnet18.pt", dl.build_resnet18(pretrained=False)),
    ]:
        model.load_state_dict(torch.load(root / "models" / filename, map_location="cpu", weights_only=True))
        model.eval()
        steps = [transforms.Resize((dl.IMG_SIZE, dl.IMG_SIZE)), transforms.ToTensor()]
        if name.startswith("ResNet"):
            steps.append(transforms.Normalize([.485, .456, .406], [.229, .224, .225]))
        for split in ("val", "test"):
            data = df[df.split == split].reset_index(drop=True)
            ds = dl.MasatiDataset(data, transforms.Compose(steps))
            loader = dl.DataLoader(ds, batch_size=dl.BATCH_SIZE)
            probs = torch.cat([model(x).softmax(1) for x, _, _ in loader]).numpy()
            y = data.occupancy_class.to_numpy()
            pred = probs.argmax(1)
            score = f1_score(y, pred, average="macro")
            print(name, split, score, confusion_matrix(y, pred), flush=True)
            row = results.loc[name]
            if split == "val":
                np.testing.assert_allclose(score, row.Val_F1_Macro)
                continue
            stats = classification_report(y, pred, output_dict=True, zero_division=0)
            macro = stats["macro avg"]
            np.testing.assert_allclose(
                [stats["accuracy"], macro["precision"], macro["recall"], score, stats["weighted avg"]["f1-score"]],
                [row.Accuracy, row.Precision_Macro, row.Recall_Macro, row.F1_Macro, row.F1_Weighted])
            predictions[name] = (data, y, pred, probs)
    a, b = predictions.values()
    dl.plot_confusion_matrices_and_comparison(a[1], a[2], b[1], b[2], results.reset_index())
    best = max(predictions, key=lambda k: results.loc[k, "Val_F1_Macro"])
    data, y, pred, probs = predictions[best]
    dl.plot_error_analysis(data, y, pred, probs, np.arange(len(y)), best)
    out = data[["filename", "n_ships", "occupancy_class"]].copy()
    for name, (_, _, labels, prob) in predictions.items():
        out[name] = labels
        out[name + "_confidence"] = prob.max(1)
    out.to_csv(root / "outputs/test_predictions.csv", index=False)


if __name__ == "__main__":
    evaluate()
