import torch
import torch.nn as nn
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score, average_precision_score
from typing import List, Tuple
from src.config import Config
from model import TGNWrapper


def train_tgn(model: TGNWrapper, snapshots: List[Data], cfg: Config, name: str, logger) -> Tuple[
    TGNWrapper, List[float]]:
    """Навчає модель TGN з детальним логуванням кроків backpropagation."""
    logger.info(f"Початок навчання моделі [{name}] на пристрої: {cfg.DEVICE}")
    model = model.to(cfg.DEVICE)
    optimizer = Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    loss_history, best_loss, patience_cnt = [], float('inf'), 0

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        model.train()
        model.reset_memory()
        epoch_loss, steps = 0.0, 0

        for i, snapshot in enumerate(snapshots):
            snapshot = snapshot.to(cfg.DEVICE)
            if snapshot.edge_index.numel() == 0:
                logger.warning(f"  [Епоха {epoch}] Сніпшот часового кроку t={i} порожній (немає ребер). Пропуск.")
                continue

            neg_edge_index = negative_sampling(
                edge_index=snapshot.edge_index,
                num_nodes=cfg.GLOBAL_NUM_NODES,
                num_neg_samples=snapshot.edge_index.size(1) * cfg.NEG_RATIO
            ).to(cfg.DEVICE)

            optimizer.zero_grad()
            z = model.get_embeddings(snapshot.x, snapshot.edge_index, t=i)

            pos_logits = model.predictor(z[snapshot.edge_index[0]], z[snapshot.edge_index[1]])
            neg_logits = model.predictor(z[neg_edge_index[0]], z[neg_edge_index[1]])

            logits = torch.cat([pos_logits, neg_logits], dim=0)
            labels = torch.cat(
                [torch.ones(pos_logits.size(0), device=cfg.DEVICE), torch.zeros(neg_logits.size(0), device=cfg.DEVICE)],
                dim=0)

            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            steps += 1

            # Детальний лог кожного кроку всередині епохи (опціонально, розкоментуйте за потреби повного трейсу)
            # logger.info(f"    [Step {steps}] Snapshot v{snapshot.version} | Batch Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / max(steps, 1)
        loss_history.append(avg_loss)

        logger.info(f"  -> [Епоха {epoch:02d}/{cfg.MAX_EPOCHS}] Завершена. Середній Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss, patience_cnt = avg_loss, 0
            cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), cfg.MODELS_DIR / f"{name.lower().replace('-', '_')}_best.pt")
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.PATIENCE:
                logger.warning(f"  [Early Stopping] Раннє зупинення активовано на епосі {epoch}. Покращення відсутнє.")
                break

    model.load_state_dict(torch.load(cfg.MODELS_DIR / f"{name.lower().replace('-', '_')}_best.pt"))
    return model, loss_history

def evaluate_model(model: TGNWrapper, train_snapshots: List[Data], eval_candidates: List[Tuple[int, int]], labels: List[int], cfg: Config) -> Tuple[float, float]:
    """Прокачує стан пам'яті через весь історичний трейн та оцінює якість."""
    model.eval()
    model.reset_memory()
    model = model.to(cfg.DEVICE)

    with torch.no_grad():
        z = None
        for i, snapshot in enumerate(train_snapshots):
            z = model.get_embeddings(snapshot.to(cfg.DEVICE).x, snapshot.edge_index, t=i)

        src_indices = torch.tensor([e[0] for e in eval_candidates], dtype=torch.long, device=cfg.DEVICE)
        dst_indices = torch.tensor([e[1] for e in eval_candidates], dtype=torch.long, device=cfg.DEVICE)
        probs = torch.sigmoid(model.predictor(z[src_indices], z[dst_indices])).cpu().numpy()

    return float(roc_auc_score(labels, probs)), float(average_precision_score(labels, probs))