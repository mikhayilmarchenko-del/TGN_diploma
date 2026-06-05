import torch
import torch.nn as nn
from torch_geometric.nn import TGNMemory, GraphConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator
from typing import Optional
from src.config import Config

class LinkPredictor(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        x = torch.cat([src, dst, src * dst], dim=-1)
        return self.mlp(x).squeeze(-1)

class TGNWrapper(nn.Module):
    def __init__(self, feat_dim: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(feat_dim, cfg.TGN_MEMORY_DIM)

        self.memory = TGNMemory(
            num_nodes      = cfg.GLOBAL_NUM_NODES,
            raw_msg_dim    = cfg.TGN_MEMORY_DIM,
            memory_dim     = cfg.TGN_MEMORY_DIM,
            time_dim       = cfg.TGN_TIME_DIM,
            message_module = IdentityMessage(cfg.TGN_MEMORY_DIM, cfg.TGN_MEMORY_DIM, cfg.TGN_TIME_DIM),
            aggregator_module = LastAggregator(),
        )
        self.gnn = GraphConv(cfg.TGN_MEMORY_DIM, cfg.TGN_EMBED_DIM)
        self.predictor = LinkPredictor(cfg.TGN_EMBED_DIM)

    def reset_memory(self) -> None:
        self.memory.reset_state()

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor, t: int) -> torch.Tensor:
        with torch.no_grad():
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                msg = self.input_proj(x[src])
                ts  = torch.full((src.size(0),), t, dtype=torch.long, device=x.device)
                self.memory.update_state(src, dst, ts, msg)

            n_id = torch.arange(self.cfg.GLOBAL_NUM_NODES, device=x.device)
            z_mem, _ = self.memory(n_id)

        z = z_mem.clone()
        if edge_index.numel() > 0:
            z = self.gnn(z, edge_index)
        return z

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, t: int, src_idx: Optional[torch.Tensor] = None, dst_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.get_embeddings(x, edge_index, t)
        if src_idx is not None and dst_idx is not None:
            return self.predictor(z[src_idx], z[dst_idx])
        return z