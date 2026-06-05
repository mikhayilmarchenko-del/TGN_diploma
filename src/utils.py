import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Без GUI
import matplotlib.pyplot as plt
from typing import List, Dict
from src.config import Config

def set_seed(seed: int) -> None:
    """Фіксує всі джерела випадковості для відтворюваних результатів."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def plot_results(static_losses: List[float], topo_losses: List[float], metrics: Dict[str, Dict[str, float]], cfg: Config) -> None:
    """Генерує фінальні графіки (Loss Curves & Metrics Bar)."""
    cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Графік 1: Криві навчання
    plt.figure(figsize=(8, 5))
    plt.plot(static_losses, label='TGN-Static (Базовий)', color='#e74c3c', linewidth=2)
    plt.plot(topo_losses, label='TGN-Topo (З топологією)', color='#2ecc71', linewidth=2)
    plt.title('Динаміка зміни функції втрат (BCE Loss) під час навчання', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Епоха навчання', fontsize=10)
    plt.ylabel('Значення Loss', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(cfg.PLOTS_DIR / "loss_comparison.png", dpi=300)
    plt.close()

    # Графік 2: Порівняння метрик на тест
    models = ['TGN-Static', 'TGN-Topo']
    auc_scores = [metrics['TGN-Static']['AUC'], metrics['TGN-Topo']['AUC']]
    ap_scores = [metrics['TGN-Static']['AP'], metrics['TGN-Topo']['AP']]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    rects1 = ax.bar(x - width/2, auc_scores, width, label='ROC-AUC', color='#3498db')
    rects2 = ax.bar(x + width/2, ap_scores, width, label='Average Precision (AP)', color='#9b59b6')

    ax.set_title('Порівняльна оцінка ефективності моделей на ATT&CK v17', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel('Значення метрики', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='lower left', fontsize=10)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig(cfg.PLOTS_DIR / "metrics_comparison.png", dpi=300)
    plt.close()
    print(f"  [Графіки успішно згенеровано та збережено в директорію: {cfg.PLOTS_DIR}]")