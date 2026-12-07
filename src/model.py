import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedMultimodalFusion(nn.Module):
    """Porte sigmoïde équilibrant ID collaboratif et contenu multimodal."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

    def forward(self, h_id: torch.Tensor, h_mm: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([h_id, h_mm], dim=-1))
        return g * h_id + (1.0 - g) * h_mm


class SENetBlock(nn.Module):
    """Pondération dynamique des 5 blocs de représentation."""

    def __init__(self, num_fields: int = 5, reduction: int = 2):
        super().__init__()
        hidden = max(1, num_fields // reduction)
        self.fc = nn.Sequential(
            nn.Linear(num_fields, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, num_fields, bias=False),
            nn.Sigmoid()
        )

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        # fields: (B, F, D)
        z = fields.mean(dim=-1)                        # (B, F)
        weights = self.fc(z).unsqueeze(-1)             # (B, F, 1)
        return fields * weights


class CrossNetV2(nn.Module):
    """Croisements polynomiaux explicites d'ordre élevé (DCNv2)."""

    def __init__(self, in_dim: int, num_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for layer in self.layers:
            xl = x0 * layer(xl) + xl
        return xl


class MM_BST_DCNv2(nn.Module):
    """Architecture hybride unique : Gated Fusion + BST + Target Attention + SENet + CrossNet-v2."""

    def __init__(self, cfg: dict):
        super().__init__()
        m_cfg = cfg["model"]
        d_cfg = cfg["data"]
        dim = m_cfg["embed_dim"]

        self.item_embedding = nn.Embedding(d_cfg["num_items"], dim, padding_idx=0)
        self.tag_embedding = nn.Embedding(d_cfg["num_tags"], dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(d_cfg["max_seq_len"], dim)

        self.mm_proj = nn.Linear(d_cfg["mm_emb_dim"], dim)
        self.gated_fusion = GatedMultimodalFusion(dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=m_cfg["num_heads"],
            dim_feedforward=dim * 2,
            dropout=m_cfg["dropout"],
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=m_cfg["num_transformer_layers"])

        # Target Attention à 4 voies : [h_k, t, h_k * t, h_k - t]
        self.target_att = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Linear(dim, 1)
        )

        # Projection du contexte (likes, views + 5 stats cosinus = 7 features)
        self.context_proj = nn.Sequential(
            nn.Linear(7, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )

        self.senet = SENetBlock(num_fields=5)
        total_dim = dim * 5
        self.cross_net = CrossNetV2(total_dim, num_layers=m_cfg["num_cross_layers"])

        mlp_layers = []
        in_d = total_dim
        for h_d in m_cfg["mlp_dims"]:
            mlp_layers.extend([nn.Linear(in_d, h_d), nn.LayerNorm(h_d), nn.GELU(), nn.Dropout(m_cfg["dropout"])])
            in_d = h_d
        self.mlp = nn.Sequential(*mlp_layers)
        self.head = nn.Linear(total_dim + in_d, 1)

    def _compute_cosine_stats(self, seq_emb: torch.Tensor, cand_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq_norm = F.normalize(seq_emb, p=2, dim=-1)                   # (B, L, 128)
        cand_norm = F.normalize(cand_emb, p=2, dim=-1).unsqueeze(1)    # (B, 1, 128)
        cos = (seq_norm * cand_norm).sum(dim=-1)                       # (B, L)

        valid_cos = cos.masked_fill(mask == 0, -1.0)
        max_cos = valid_cos.max(dim=-1).values
        lengths = mask.sum(dim=-1).clamp(min=1.0)
        mean_cos = (cos * mask).sum(dim=-1) / lengths
        last_cos = cos[:, -1]
        sim_diff = max_cos - mean_cos
        hist_len_norm = lengths / seq_emb.size(1)

        return torch.stack([max_cos, mean_cos, last_cos, sim_diff, hist_len_norm], dim=-1)

    def _encode_item(self, item_ids: torch.Tensor, tag_ids: torch.Tensor, raw_emb: torch.Tensor) -> torch.Tensor:
        h_id = self.item_embedding(item_ids) + self.tag_embedding(tag_ids).mean(dim=-2)
        h_mm = self.mm_proj(F.normalize(raw_emb, p=2, dim=-1))
        return self.gated_fusion(h_id, h_mm)

    def forward(self, batch: dict) -> torch.Tensor:
        seq_ids, seq_tags, seq_emb, mask = batch["seq_ids"], batch["seq_tags"], batch["seq_emb"], batch["mask"]
        cand_id, cand_tags, cand_emb = batch["cand_id"], batch["cand_tags"], batch["cand_emb"]

        # 1. Statistiques cosinus (5 features) + contexte (2 features)
        cos_stats = self._compute_cosine_stats(seq_emb, cand_emb, mask)
        ctx_vec = self.context_proj(torch.cat([batch["context"], cos_stats], dim=-1))

        # 2. Encodage multimodal fusionné
        h_seq = self._encode_item(seq_ids, seq_tags, seq_emb)          # (B, L, D)
        t = self._encode_item(cand_id, cand_tags, cand_emb)            # (B, D)

        # 3. Transformer Encoder avec position et masque
        positions = torch.arange(h_seq.size(1), device=h_seq.device).unsqueeze(0)
        h_seq = h_seq + self.pos_embedding(positions)
        key_padding_mask = (mask == 0)
        h_seq = self.transformer(h_seq, src_key_padding_mask=key_padding_mask)

        # 4. Target Attention à 4 voies
        t_exp = t.unsqueeze(1).expand_as(h_seq)
        att_in = torch.cat([h_seq, t_exp, h_seq * t_exp, h_seq - t_exp], dim=-1)
        scores = self.target_att(att_in).squeeze(-1).masked_fill(key_padding_mask, -1e9)
        att_weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        att_pool = (h_seq * att_weights).sum(dim=1)

        # 5. Pooling complémentaire + SENet + CrossNet-v2 + MLP
        lengths = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_pool = (h_seq * mask.unsqueeze(-1)).sum(dim=1) / lengths
        recent_pool = h_seq[:, -5:, :].mean(dim=1)

        fields = torch.stack([t, att_pool, recent_pool, mean_pool, ctx_vec], dim=1)  # (B, 5, D)
        x0 = self.senet(fields).flatten(start_dim=1)                                 # (B, 5*D)

        x_cross = self.cross_net(x0)
        x_deep = self.mlp(x0)
        logits = self.head(torch.cat([x_cross, x_deep], dim=-1)).squeeze(-1)
        return logits