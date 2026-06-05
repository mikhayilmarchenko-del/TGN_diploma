import torch
from pathlib import Path
from typing import Optional

class Config:
    """Централізоване сховище всіх гіперпараметрів та шляхів."""
    # --- Директорії ---
    DATA_DIR    = Path("data/raw")
    PROC_DIR    = Path("data/processed")
    RESULTS_DIR = Path("results")
    PLOTS_DIR   = Path("results/plots")
    MODELS_DIR  = Path("results/models")

    # --- URL та імена файлів версій ATT&CK ---
    VERSIONS = {
        12: {
            "file": "enterprise-attack-12.1.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-12.1.json",
        },
        13: {
            "file": "enterprise-attack-13.1.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-13.1.json",
        },
        14: {
            "file": "enterprise-attack-14.1.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-14.1.json",
        },
        15: {
            "file": "enterprise-attack-15.1.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-15.1.json",
        },
        16: {
            "file": "enterprise-attack-16.1.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-16.1.json",
        },
        17: {
            "file": "enterprise-attack-17.0.json",
            "url":  "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
                    "master/enterprise-attack/enterprise-attack-17.0.json",
        },
    }

    # --- Версії для навчання та тестова версія ---
    TRAIN_VERSIONS = [12, 13, 14, 15, 16]   # snapshot-и для навчання
    TEST_VERSION   = 17                       # еталон для валідації

    # --- Розмірності ознак ---
    TFIDF_COMPONENTS = 50    # кількість LSA-компонент для семантичних ознак
    STRUCT_DIM       = 8     # структурні ознаки (тип вузла, довжина імені тощо)
    GRAPH_DIM        = 6     # графові ознаки (ступінь, centrality тощо)
    SEMANTIC_DIM     = 50    # семантичні ознаки (TF-IDF + LSA)
    TOPO_DIM         = 5     # топологічні ознаки еволюції (delta-вектор)

    STATIC_DIM    = STRUCT_DIM + GRAPH_DIM + SEMANTIC_DIM   # 64
    TOPO_FULL_DIM = STATIC_DIM + TOPO_DIM                  # 69

    # --- Гіперпараметри TGN ---
    TGN_MEMORY_DIM = 64    # розмір вектора пам'яті кожного вузла
    TGN_TIME_DIM   = 16    # розмірність часового кодування
    TGN_EMBED_DIM  = 64    # розмірність виходу GNN-агрегатора

    # --- Навчання ---
    LR           = 0.0005   # швидкість навчання (Adam)
    WEIGHT_DECAY = 1e-5     # L2-регуляризація
    MAX_EPOCHS   = 60       # кількість епох
    BATCH_SIZE   = 256
    NEG_RATIO    = 3        # відношення neg:pos при негативному семплюванні
    PATIENCE     = 10       # раннє зупинення (early stopping)
    SEED         = 42

    # --- Пристрій ---
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Глобальна кількість вузлів (заповнюється після парсингу)
    GLOBAL_NUM_NODES: Optional[int] = None