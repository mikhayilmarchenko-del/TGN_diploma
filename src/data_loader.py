import json
import pickle
import numpy as np
import networkx as nx
import torch
from typing import Dict, List, Tuple, Set, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from src.config import Config


def download_stix(cfg: Config, logger) -> None:
    """Завантажує STIX JSON-файли ATT&CK для всіх версій із GitHub."""
    try:
        import requests
    except ImportError:
        raise ImportError("Встановіть бібліотеку requests: pip install requests")

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)

    for ver, info in cfg.VERSIONS.items():
        dst = cfg.DATA_DIR / info["file"]
        if dst.exists():
            logger.info(f"[Кеш] ATT&CK v{ver} вже існує локально: {dst.name}")
            continue

        logger.info(f"Завантаження ATT&CK v{ver} з віддаленого репозиторію...")
        resp = requests.get(info["url"], timeout=120)
        resp.raise_for_status()
        dst.write_bytes(resp.content)
        logger.info(f"Успішно завантажено v{ver} ({len(resp.content) // 1024} KB)")


def _stix_type_label(stix_type: str) -> str:
    mapping = {
        "attack-pattern": "technique",
        "intrusion-set": "group",
        "tool": "tool",
        "malware": "malware",
        "course-of-action": "mitigation",
        "x-mitre-tactic": "tactic",
    }
    return mapping.get(stix_type, "other")


def parse_stix_version(cfg: Config, version: int) -> Tuple[Dict, nx.DiGraph]:
    path = cfg.DATA_DIR / cfg.VERSIONS[version]["file"]
    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)

    objects = bundle.get("objects", [])
    nodes: Dict[str, Dict] = {}
    for obj in objects:
        stix_type = obj.get("type", "")
        if stix_type not in ("attack-pattern", "intrusion-set", "tool", "malware", "course-of-action",
                             "x-mitre-tactic"):
            continue
        if obj.get("revoked", False) or obj.get("x_mitre_deprecated", False):
            continue

        sid = obj["id"]
        nodes[sid] = {
            "name": obj.get("name", ""),
            "type": _stix_type_label(stix_type),
            "description": obj.get("description", ""),
        }

    G = nx.DiGraph()
    for nid, attrs in nodes.items():
        G.add_node(nid, **attrs)

    for obj in objects:
        if obj.get("type") != "relationship" or obj.get("revoked", False):
            continue
        src, dst, rel = obj.get("source_ref", ""), obj.get("target_ref", ""), obj.get("relationship_type", "")
        if src in nodes and dst in nodes:
            G.add_edge(src, dst, rel_type=rel)

    return nodes, G


def parse_all(cfg: Config, logger) -> Tuple[Dict[int, Dict], Dict[int, nx.DiGraph]]:
    cache_file = cfg.PROC_DIR / "parsed_graphs.pkl"
    cfg.PROC_DIR.mkdir(parents=True, exist_ok=True)

    if cache_file.exists():
        logger.info("[Кеш] Завантаження розпарсених структурованих графів з локального кешу...")
        with open(cache_file, "rb") as f:
            all_nodes, all_graphs = pickle.load(f)
        return all_nodes, all_graphs

    all_nodes, all_graphs = {}, {}
    for ver in cfg.VERSIONS:
        logger.info(f"Парсинг сирих STIX даних для версії ATT&CK v{ver}...")
        nodes, G = parse_stix_version(cfg, ver)
        all_nodes[ver], all_graphs[ver] = nodes, G
        logger.info(f"v{ver} оброблено: знайдено унікальних вузлів = {G.number_of_nodes()}, активних зв'язків = {G.number_of_edges()}")

    with open(cache_file, "wb") as f:
        pickle.dump((all_nodes, all_graphs), f)
    return all_nodes, all_graphs


def _print_graph_stats(all_graphs: Dict) -> None:
    print("\n  Статистика графів ATT&CK:")
    print(f"  {'Версія':>7} | {'Вузлів':>7} | {'Ребер':>7} | {'Щільність':>10}")
    print("  " + "-" * 45)
    for ver in sorted(all_graphs):
        G = all_graphs[ver]
        n, e = G.number_of_nodes(), G.number_of_edges()
        dens = e / (n * (n - 1)) if n > 1 else 0
        print(f"  {'v' + str(ver):>7} | {n:>7} | {e:>7} | {dens:>10.6f}")
    print()


def _compute_structural_features(attrs: Dict) -> np.ndarray:
    type_map = {"technique": 1, "group": 2, "tool": 3, "malware": 4, "mitigation": 5, "tactic": 6}
    t = type_map.get(attrs.get("type", ""), 0) / 6.0
    name, desc = attrs.get("name", ""), attrs.get("description", "")
    return np.array([t, min(len(name) / 100.0, 1.0), min(len(desc) / 2000.0, 1.0), 1.0 if desc else 0.0,
                     1.0 if "." in name else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _build_semantic_model(all_nodes: Dict[int, Dict], cfg: Config) -> Tuple[TfidfVectorizer, TruncatedSVD]:
    corpus = []
    for ver_nodes in all_nodes.values():
        for attrs in ver_nodes.values():
            corpus.append((attrs.get("name", "") + " " + attrs.get("description", "")).strip() or "unknown")
    vec = TfidfVectorizer(max_features=5000, sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    mat = vec.fit_transform(corpus)
    svd = TruncatedSVD(n_components=cfg.TFIDF_COMPONENTS, random_state=cfg.SEED)
    svd.fit(mat)
    return vec, svd


def _compute_topo_features(node_id: str, version: int, all_graphs: Dict[int, nx.DiGraph]) -> np.ndarray:
    versions_sorted = sorted(all_graphs.keys())
    ver_idx = versions_sorted.index(version)
    G_cur = all_graphs[version]
    n_cur = G_cur.number_of_nodes()

    age = sum(1 for v in versions_sorted[:ver_idx + 1] if node_id in all_graphs[v])
    age_norm = age / max(len(versions_sorted), 1)
    is_new = 1.0 if (ver_idx == 0 or node_id not in all_graphs[versions_sorted[ver_idx - 1]]) else 0.0

    if ver_idx == 0 or is_new:
        return np.array([0.0, 0.0, 0.0, is_new, age_norm], dtype=np.float32)

    G_prev = all_graphs[versions_sorted[ver_idx - 1]]
    n_prev = G_prev.number_of_nodes()

    def _safe_deg(G, nid, deg_fn, n):
        return deg_fn(nid) / (n - 1) if nid in G and n > 1 else 0.0

    d_in = _safe_deg(G_cur, node_id, G_cur.in_degree, n_cur) - _safe_deg(G_prev, node_id, G_prev.in_degree, n_prev)
    d_out = _safe_deg(G_cur, node_id, G_cur.out_degree, n_cur) - _safe_deg(G_prev, node_id, G_prev.out_degree, n_prev)
    try:
        d_pr = nx.pagerank(G_cur, max_iter=30, tol=1e-4).get(node_id, 0.0) - nx.pagerank(G_prev, max_iter=30,
                                                                                         tol=1e-4).get(node_id, 0.0)
    except:
        d_pr = 0.0

    return np.array([d_in, d_out, d_pr, is_new, age_norm], dtype=np.float32)


def build_features(all_nodes: Dict[int, Dict], all_graphs: Dict[int, nx.DiGraph], cfg: Config,
                   topology: bool = False) -> Dict[int, Dict[str, np.ndarray]]:
    mode = "topo" if topology else "static"
    cache_file = cfg.PROC_DIR / f"features_{mode}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f: return pickle.load(f)

    sem_cache = cfg.PROC_DIR / "semantic_model.pkl"
    if sem_cache.exists():
        with open(sem_cache, "rb") as f:
            vectorizer, svd = pickle.load(f)
    else:
        vectorizer, svd = _build_semantic_model(all_nodes, cfg)
        with open(sem_cache, "wb") as f:
            pickle.dump((vectorizer, svd), f)

    all_features = {}
    for version in sorted(all_nodes.keys()):
        G, ver_nodes, ver_feats = all_graphs[version], all_nodes[version], {}
        try:
            pr_map = nx.pagerank(G, max_iter=50, tol=1e-4)
        except:
            pr_map = {n: 0.0 for n in G.nodes()}
        n = G.number_of_nodes()

        for node_id, attrs in ver_nodes.items():
            s_feat = _compute_structural_features(attrs)
            in_deg = G.in_degree(node_id) / max(n - 1, 1) if n > 1 else 0.0
            out_deg = G.out_degree(node_id) / max(n - 1, 1) if n > 1 else 0.0
            g_feat = np.array(
                [in_deg, out_deg, (in_deg + out_deg) / 2.0, 0.0, nx.clustering(G.to_undirected(), node_id),
                 pr_map.get(node_id, 0.0)], dtype=np.float32)

            text = (attrs.get("name", "") + " " + attrs.get("description", "")).strip() or "unknown"
            sem_feat = svd.transform(vectorizer.transform([text]))[0].astype(np.float32)
            feat = np.concatenate([s_feat, g_feat, sem_feat])

            if topology:
                feat = np.concatenate([feat, _compute_topo_features(node_id, version, all_graphs)])
            ver_feats[node_id] = feat.astype(np.float32)

        all_features[version] = ver_feats

    # Стандартизація
    all_vecs = [v for vf in all_features.values() for v in vf.values()]
    scaler = StandardScaler().fit(np.stack(all_vecs))
    for vf in all_features.values():
        for nid in vf: vf[nid] = scaler.transform(vf[nid].reshape(1, -1))[0].astype(np.float32)

    with open(cache_file, "wb") as f:
        pickle.dump(all_features, f)
    return all_features


def build_snapshot_data(all_nodes: Dict[int, Dict], all_graphs: Dict[int, nx.DiGraph],
                        all_features: Dict[int, Dict[str, np.ndarray]], global_node2idx: Dict[str, int], cfg: Config,
                        versions: Optional[List[int]] = None) -> List[Data]:
    if versions is None: versions = sorted(all_graphs.keys())
    snapshots = []
    for ver in versions:
        G, ver_feats = all_graphs[ver], all_features.get(ver, {})
        feat_dim = next(iter(ver_feats.values())).shape[0] if ver_feats else cfg.STATIC_DIM
        x = np.zeros((cfg.GLOBAL_NUM_NODES, feat_dim), dtype=np.float32)
        for nid, feat in ver_feats.items():
            if nid in global_node2idx: x[global_node2idx[nid]] = feat

        edges = [[global_node2idx[s], global_node2idx[d]] for s, d in G.edges() if
                 s in global_node2idx and d in global_node2idx]
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0),
                                                                                                      dtype=torch.long)
        snapshots.append(Data(x=torch.tensor(x, dtype=torch.float), edge_index=edge_index, version=ver))
    return snapshots


def get_new_edges(all_graphs: Dict[int, nx.DiGraph], from_version: int, to_version: int,
                  global_node2idx: Dict[str, int]) -> Set[Tuple[int, int]]:
    old_edges = set(all_graphs[from_version].edges())
    new_edges_raw = set(all_graphs[to_version].edges()) - old_edges
    return {(global_node2idx[s], global_node2idx[d]) for s, d in new_edges_raw if
            s in global_node2idx and d in global_node2idx}


def build_eval_candidates(new_edges: Set[Tuple[int, int]], existing_edges: Set[Tuple[int, int]], num_nodes: int,
                          neg_ratio: int = 5, seed: int = 42) -> Tuple[List[Tuple[int, int]], List[int]]:
    rng = np.random.default_rng(seed)
    pos = list(new_edges)
    neg, needed, attempts = [], len(pos) * neg_ratio, 0
    while len(neg) < needed and attempts < needed * 20:
        s, d = int(rng.integers(0, num_nodes)), int(rng.integers(0, num_nodes))
        if s != d and (s, d) not in existing_edges and (s, d) not in new_edges:
            neg.append((s, d))
        attempts += 1
    return pos + neg, [1] * len(pos) + [0] * len(neg)