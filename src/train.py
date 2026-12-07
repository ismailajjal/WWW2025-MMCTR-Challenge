import argparse
import os
import yaml
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from dataloader import build_dataloader
from model import MM_BST_DCNv2


def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch)
            preds.extend(torch.sigmoid(logits).cpu().tolist())
            targets.extend(batch["label"].cpu().tolist())
    return roc_auc_score(targets, preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/dataset_config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(cfg["training"]["checkpoint_path"]), exist_ok=True)

    train_loader = build_dataloader(
        cfg["data"]["train_path"], cfg["data"]["item_info_path"],
        batch_size=cfg["training"]["batch_size"], max_seq_len=cfg["data"]["max_seq_len"], shuffle=True
    )
    valid_loader = build_dataloader(
        cfg["data"]["valid_path"], cfg["data"]["item_info_path"],
        batch_size=cfg["training"]["batch_size"], max_seq_len=cfg["data"]["max_seq_len"], shuffle=False
    )

    model = MM_BST_DCNv2(cfg).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    best_auc = 0.0
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['training']['epochs']}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_auc = evaluate(model, valid_loader, device)
        print(f"Epoch {epoch} | Loss: {total_loss / len(train_loader):.4f} | Valid AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), cfg["training"]["checkpoint_path"])
            print(f"  -> Nouveau meilleur modèle sauvegardé (AUC: {best_auc:.4f})")


if __name__ == "__main__":
    main()