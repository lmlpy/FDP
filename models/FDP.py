import torch
import torch.nn as nn
import torch.nn.functional as F

class FDP(nn.Module):
    def __init__(self, config, prototype_bank):
        super().__init__()
        self.device = config.device
        self.k = config.k; self.mk = config.mk
        self.pri_dim = config.pri_dim; self.aux_dim = config.aux_dim; self.cls_token_dim = config.cls_token_dim
        self.num_queries = config.L; self.dropout = config.dropout; self.num_heads = config.num_heads
        self.reconstruction_temperature = getattr(config, 'reconstruction_temperature', 0.0001)
        expected_dim = self.pri_dim + self.aux_dim + self.cls_token_dim
        if prototype_bank.ndim != 2 or prototype_bank.shape[1] != expected_dim:
            raise ValueError(
                f"Expected prototype bank shape [M, {expected_dim}], got {tuple(prototype_bank.shape)}"
            )
        if self.k > prototype_bank.shape[0]:
            raise ValueError(f"k={self.k} exceeds prototype bank size {prototype_bank.shape[0]}")

        # Initialize memory banks
        bank_values = prototype_bank[:, :-self.cls_token_dim].detach()
        bank_keys = prototype_bank[:, -self.cls_token_dim:].detach()
        self.register_buffer('mixed_prototype_bank_values', bank_values, persistent=False)
        self.register_buffer('mixed_prototype_bank_keys', bank_keys, persistent=False)
        self.register_buffer(
            'mixed_prototype_bank_keys_norm',
            F.normalize(bank_keys, p=2, dim=1),
            persistent=False,
        )

        # Learnable query vectors Q (L, dim)
        self.queries = nn.Parameter(torch.randn(self.num_queries, self.pri_dim))
        # Cross-attention layer
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.pri_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True)
        # Layer normalization
        self.norm = nn.LayerNorm(self.pri_dim)
        # Output projection
        self.proj = nn.Linear(self.num_queries, self.k)
        # Zero convolution
        self.zero_conv = nn.Linear(self.aux_dim, self.aux_dim, bias=False)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.queries, mean=0, std=0.02)
        nn.init.constant_(self.proj.weight, 0)
        nn.init.constant_(self.proj.bias, 0)
        nn.init.zeros_(self.zero_conv.weight)

    def trainable_parameters(self):
        """Return every parameter optimized during FDP phase-one training."""
        modules = (self.cross_attn, self.norm, self.proj, self.zero_conv)
        return [self.queries] + [parameter for module in modules for parameter in module.parameters()]

    def knn_by_cls_token(self, cls_token, k=64, distance_metric='cosine'):
        """KNN search using CLS token as query"""
        batch_size, dim = cls_token.shape

        cls_token_norm = F.normalize(cls_token, p=2, dim=1)
        similarities = torch.mm(cls_token_norm, self.mixed_prototype_bank_keys_norm.t())
        distances = 1 - similarities

        # Select top-k nearest neighbors
        _, indices = torch.topk(distances, k=k, dim=1, largest=False)

        # Gather corresponding bank values
        cls_related_bank = torch.gather(
            self.mixed_prototype_bank_values.unsqueeze(0).expand(batch_size, -1, -1),
            dim=1,
            index=indices.unsqueeze(-1).expand(-1, -1, self.mixed_prototype_bank_values.shape[1])).detach()

        return cls_related_bank, indices

    def dpa(self, bank_pri, q_pri):
        # Ensure 3D input (batch_size, seq_len, dim)
        if q_pri.dim() == 2:
            q_pri = q_pri.unsqueeze(0)
        # Expand queries (batch_size, m, dim)
        queries = self.queries.unsqueeze(0).expand(q_pri.size(0), -1, -1)
        # Cross-attention: query posterior information
        DI, _ = self.cross_attn(
            query=queries,
            key=q_pri,
            value=q_pri
        )  # (batch_size, m, dim)
        # Residual + layer norm
        DI = self.norm(DI + queries)
        # Project to codebook space
        values_update = self.proj(DI.permute(0, 2, 1)).permute(0, 2, 1)  # (batch_size, m, dim)
        bank_dyn = bank_pri + values_update

        return bank_dyn

    def cpr(self, bank_aux, bank_pri, q_aux, q_pri):
        # Apply zero convolution
        bank_aux = self.zero_conv(bank_aux).sigmoid() * bank_aux
        # Concatenate with ResNet component
        fuse_bank = torch.concat([bank_pri, bank_aux], dim=2)

        batch_size, seq_length, _ = q_pri.shape
        dim, h, w = self.pri_dim+self.aux_dim, int(seq_length**0.5), int(seq_length**0.5)
        if h * w != seq_length:
            raise ValueError(f"Patch sequence length must be a perfect square, got {seq_length}")
        # Feature reconstruction via bank
        q_pri_norm = F.normalize(q_pri, p=2, dim=-1)
        bank_pri_norm = F.normalize(bank_pri, p=2, dim=-1)
        # Compute cosine distances
        distances = 1 - torch.einsum('bsd,bkd->bsk', q_pri_norm, bank_pri_norm)
        # Convert distances to weights
        weights = F.softmax(
            (1 / (distances + 1e-6)) / self.reconstruction_temperature,
            dim=-1,
        )
        # Weighted reconstruction
        rec_fuse = torch.einsum('bsk,bkd->bsd', weights, fuse_bank)
        # Reshape back to spatial format
        rec_features_fuse = rec_fuse.permute(0, 2, 1).view(batch_size, dim, h, w)

        # Apply zero convolution with gating
        q_aux = self.zero_conv(q_aux).sigmoid() * q_aux
        q_fuse = torch.concat([q_pri, q_aux], dim=2)
        q_features_fuse = q_fuse.permute(0, 2, 1).view(batch_size, dim, h, w)

        return q_features_fuse, rec_features_fuse


    def forward(self, features, cls_token):
        cls_related_bank, _ = self.knn_by_cls_token(cls_token, k=self.k)

        # Split into ResNet(aux) and DINOv3(pri) components
        prototype_bank_pri = cls_related_bank[:, :, :self.pri_dim]
        prototype_bank_aux = cls_related_bank[:, :, self.pri_dim:]
        bs, c, h, w = features.shape
        posterior_seq = features.view(bs, c, h * w).permute(0, 2, 1)
        q_aux = posterior_seq[:, :, self.pri_dim:]
        q_pri = posterior_seq[:, :, :self.pri_dim]

        prototype_bank_dyn = self.dpa(prototype_bank_pri, q_pri)
        que_fuse, rec_fuse = self.cpr(prototype_bank_aux, prototype_bank_dyn, q_aux, q_pri)

        return que_fuse, rec_fuse
