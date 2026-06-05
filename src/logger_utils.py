import logging
import sys
from typing import Dict, List, Tuple
import networkx as nx


def setup_logger(name: str = "ATTACK_EVAL") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


class GraphEvolutionTracker:
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def log_graph_snapshot(self, version: int, G: nx.DiGraph, nodes_dict: Dict[str, Dict]):
        self.logger.info(f"=== [АНАЛІЗ СНІПШОТУ v{version}] ===")
        self.logger.info(f"Загальна кількість вузлів: {G.number_of_nodes()}")
        self.logger.info(f"Загальна кількість ребер: {G.number_of_edges()}")

        types_count = {}
        for _, attrs in G.nodes(data=True):
            t = attrs.get("type", "unknown")
            types_count[t] = types_count.get(t, 0) + 1

        self.logger.info(f"Розподіл вузлів за типами у v{version}:")
        for t, count in types_count.items():
            self.logger.info(f"  - {t}: {count}")

    def track_evolution(self, v_prev: int, v_curr: int, G_prev: nx.DiGraph, G_curr: nx.DiGraph, nodes_prev: Dict,
                        nodes_curr: Dict) -> List[str]:
        """
        Проводить аналіз змін та повертає список текстових рядків логу
        для подальшої передачі в Gemini API.
        """
        local_buffer = []

        def _log_and_save(msg: str):
            self.logger.info(msg)
            local_buffer.append(msg)

        _log_and_save(f"\n>>> ЕВОЛЮЦІЯ: v{v_prev} -> v{v_curr} <<<")

        # 1. Аналіз Вузлів
        nodes_p_set = set(G_prev.nodes())
        nodes_c_set = set(G_curr.nodes())

        added_nodes = nodes_c_set - nodes_p_set
        removed_nodes = nodes_p_set - nodes_c_set
        retained_nodes = nodes_p_set & nodes_c_set

        _log_and_save(
            f"[ВУЗЛИ] Додано: {len(added_nodes)} | Вилучено: {len(removed_nodes)} | Збережено: {len(retained_nodes)}")

        if added_nodes:
            _log_and_save("--- СПИСОК НОВИХ ВУЗЛІВ ---")
            for nid in sorted(added_nodes):
                attrs = nodes_curr.get(nid, {})
                _log_and_save(f"  [+] ID: {nid} | Тип: {attrs.get('type')} | Назва: {attrs.get('name')}")

        if removed_nodes:
            _log_and_save("--- СПИСОК ВИЛУЧЕНИХ ВУЗЛІВ ---")
            for nid in sorted(removed_nodes):
                attrs = nodes_prev.get(nid, {})
                _log_and_save(f"  [-] ID: {nid} | Тип: {attrs.get('type')} | Назва: {attrs.get('name')}")

        # 2. Аналіз Ребер
        edges_p_set = set(G_prev.edges())
        edges_c_set = set(G_curr.edges())

        added_edges = edges_c_set - edges_p_set
        removed_edges = edges_p_set - edges_c_set

        _log_and_save(f"[ЗВ'ЯЗКИ] Додано нових ребер: {len(added_edges)} | Вилучено ребер: {len(removed_edges)}")

        if added_edges:
            _log_and_save("--- СПИСОК НОВИХ ЗВ'ЯЗКІВ ---")
            for src, dst in sorted(added_edges):
                rel_type = G_curr[src][dst].get("rel_type", "relates-to")
                src_name = nodes_curr.get(src, {}).get("name", src)
                dst_name = nodes_curr.get(dst, {}).get("name", dst)
                _log_and_save(f"  [+ Ребро] ({src_name}) --[{rel_type}]--> ({dst_name})")

        if removed_edges:
            _log_and_save("--- СПИСОК ВИЛУЧЕНИХ ЗВ'ЯЗКІВ ---")
            for src, dst in sorted(removed_edges):
                rel_type = G_prev[src][dst].get("rel_type", "relates-to")
                src_name = nodes_prev.get(src, {}).get("name", src)
                dst_name = nodes_prev.get(dst, {}).get("name", dst)
                _log_and_save(f"  [- Ребро] ({src_name}) --[{rel_type}]--> ({dst_name})")

        _log_and_save(f"==========================================")
        return local_buffer