import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader


class MMCTRDataset(Dataset):
    """Charge les interactions et effectue le lookup dynamique dans item_info.parquet."""

    def __init__(self, parquet_path: str, item_info_path: str, max_seq_len: int = 50, is_test: bool = False):
        self.df = pl.read_parquet(parquet_path)
        self.max_seq_len = max_seq_len
        self.is_test = is_test

        # Chargement du catalogue (index 0 = padding)
        item_df = pl.read_parquet(item_info_path).sort("item_id")
        self.item_tags = np.vstack(item_df["item_tags"].to_numpy()).astype(np.int64)
        self.item_emb = np.vstack(item_df["item_emb_d128"].to_numpy()).astype(np.float32)

        self.item_id = self.df["item_id"].to_numpy().astype(np.int64)
        self.item_seq = np.vstack(self.df["item_seq"].to_numpy())[:, -max_seq_len:].astype(np.int64)
        self.likes = self.df["likes_level"].to_numpy().astype(np.float32)
        self.views = self.df["views_level"].to_numpy().astype(np.float32)

        if not self.is_test:
            self.labels = self.df["label"].to_numpy().astype(np.float32)
        else:
            self.ids = self.df["ID"].to_numpy().astype(np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        seq_ids = self.item_seq[idx]                          # (50,)
        cand_id = self.item_id[idx]                           # scalaire
        mask = (seq_ids > 0).astype(np.float32)               # (50,)

        batch = {
            "seq_ids": torch.tensor(seq_ids, dtype=torch.long),
            "seq_tags": torch.tensor(self.item_tags[seq_ids], dtype=torch.long),
            "seq_emb": torch.tensor(self.item_emb[seq_ids], dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.float32),
            "cand_id": torch.tensor(cand_id, dtype=torch.long),
            "cand_tags": torch.tensor(self.item_tags[cand_id], dtype=torch.long),
            "cand_emb": torch.tensor(self.item_emb[cand_id], dtype=torch.float32),
            "context": torch.tensor([self.likes[idx], self.views[idx]], dtype=torch.float32),
        }

        if not self.is_test:
            batch["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        else:
            batch["ID"] = torch.tensor(self.ids[idx], dtype=torch.long)

        return batch


def build_dataloader(parquet_path: str, item_info_path: str, batch_size: int,
                     max_seq_len: int = 50, shuffle: bool = False, is_test: bool = False):
    dataset = MMCTRDataset(parquet_path, item_info_path, max_seq_len=max_seq_len, is_test=is_test)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)