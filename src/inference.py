import argparse
import zipfile
import yaml
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dataloader import build_dataloader
from model import MM_BST_DCNv2


def post_group_softmax(logits: np.ndarray, group_size: int = 5) -> np.ndarray:
    """Calibration Post-Group Softmax par session de 5 vidéos candidates."""
    if len(logits) % group_size == 0:
        grouped = logits.reshape(-1, group_size)
        grouped = grouped - grouped.max(axis=1, keepdims=True)
        probs = np.exp(grouped) / np.exp(grouped).sum(axis=1, keepdims=True)
        return probs.reshape(-1)
    return 1.0 / (1.0 + np.exp(-logits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/dataset_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_mm_bst_dcnv2.pt")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = build_dataloader(
        cfg["data"]["test_path"], cfg["data"]["item_info_path"],
        batch_size=cfg["training"]["batch_size"], max_seq_len=cfg["data"]["max_seq_len"],
        shuffle=False, is_test=True
    )

    model = MM_BST_DCNv2(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    all_ids, all_logits = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inférence Test"):
            all_ids.extend(batch["ID"].tolist())
            batch = {k: v.to(device) for k, v in batch.items() if k != "ID"}
            logits = model(batch)
            all_logits.extend(logits.cpu().tolist())

    logits_arr = np.array(all_logits, dtype=np.float64)
    preds = post_group_softmax(logits_arr, group_size=cfg["inference"]["group_size"])

    sub = pd.DataFrame({"ID": all_ids, "pred": preds})
    assert len(sub) == 379142, f"Erreur longueur : {len(sub)}"
    assert not sub["pred"].isna().any(), "Valeurs NaN détectées !"

    csv_path = cfg["inference"]["output_csv"]
    zip_path = cfg["inference"]["output_zip"]
    sub.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path)

    print(f"Soumission générée avec succès : {zip_path} ({len(sub)} lignes)")


if __name__ == "__main__":
    main()