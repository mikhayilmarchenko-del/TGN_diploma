"""
=============================================================================
Flask Веб-сервер інтерактивної еволюції та топологічного аналізу TGN MITRE ATT&CK
=============================================================================
"""
import os
import json
import time
from flask import Flask, render_template, Response

# Імпорт модулів архітектури TGN
from config import Config
from utils import set_seed
from data_loader import (
    download_stix, parse_all, get_new_edges,
    build_eval_candidates, build_features, build_snapshot_data
)
from model import TGNWrapper
from engine import train_tgn, evaluate_model

app = Flask(__name__)

class WebStreamLogger:
    def __init__(self, emit_func, log_type='warmup'):
        self.emit_func = emit_func
        self.log_type = log_type

    def info(self, msg, *args, **kwargs):
        if args:
            try: msg = msg % args
            except Exception: pass
        print(f"[{self.log_type.upper()}] {msg}")
        self.emit_func(msg, self.log_type)

    def warning(self, msg, *args, **kwargs): self.info(f"⚠️ ПОПЕРЕДЖЕННЯ: {msg}", *args, **kwargs)
    def error(self, msg, *args, **kwargs): self.info(f"❌ ПОМИЛКА: {msg}", *args, **kwargs)


@app.route('/')
def index():
    return render_template('index.html')


def pipeline_stream_generator():
    cfg = Config()
    set_seed(cfg.SEED)

    message_queue = []
    def queue_emitter(msg: str, log_type: str):
        message_queue.append({'message': msg, 'type': log_type})

    def format_sse(msg: str, log_type: str = 'log', metrics: dict = None, graph_event: dict = None) -> str:
        payload = {'message': msg, 'type': log_type}
        if metrics: payload['metrics'] = metrics
        if graph_event: payload['graph_event'] = graph_event
        return f"data: {json.dumps(payload)}\n\n"

    def flush_queue(metrics_data=None):
        lines = []
        while message_queue:
            item = message_queue.pop(0)
            lines.append(format_sse(item['message'], item['type'], metrics=metrics_data))
        return lines

    yield format_sse(">>> Ініціалізація інтерактивного конвеєру моделювання топологічної еволюції кіберзагроз...", 'log')
    time.sleep(0.2)

    warmup_logger = WebStreamLogger(queue_emitter, 'warmup')
    memory_logger = WebStreamLogger(queue_emitter, 'memory')

    # --- КРОК 1 & 2. ЗАВАНТАЖЕННЯ ТА СИНТАКСИЧНИЙ АНАЛІЗ ---
    yield format_sse("Перевірка локального сховища та парсинг релізів MITRE ATT&CK STIX...", 'warmup')
    download_stix(cfg, warmup_logger)
    for s_line in flush_queue(): yield s_line

    all_nodes, all_graphs = parse_all(cfg, warmup_logger)
    for s_line in flush_queue(): yield s_line

    yield format_sse("Синтаксичний аналіз релізів завершено. Побудова глобальної матриці сутностей...", 'warmup')

    all_unique_nodes = set()
    for ver_nodes in all_nodes.values():
        all_unique_nodes.update(ver_nodes.keys())
    global_node2idx = {nid: idx for idx, nid in enumerate(sorted(all_unique_nodes))}
    cfg.GLOBAL_NUM_NODES = len(global_node2idx)

    yield format_sse(f"Глобальний граф успішно сформовано. Всього унікальних сутностей у базі: {cfg.GLOBAL_NUM_NODES}.", 'warmup',
                     metrics={'global_nodes': cfg.GLOBAL_NUM_NODES})
    time.sleep(0.4)

    # --- КРОК 3. ІНТЕРАКТИВНЕ МОДЕЛЮВАННЯ ТОПОЛОГІЧНОЇ ЕВОЛЮЦІЇ ---
    yield format_sse(">>> Активація візуалізатора Vis.js. Запуск диференціального відтворення графів...", 'evolution')
    versions_sorted = sorted(all_graphs.keys())

    for idx in range(len(versions_sorted) - 1):
        v_p = versions_sorted[idx]
        v_c = versions_sorted[idx + 1]

        status_text = f"Диференціальний аналіз структурних змін: v{v_p} -> v{v_c}"
        yield format_sse(f"=== {status_text} ===", 'evolution',
                         metrics={'current_version': v_c, 'evolution_status': status_text})

        nodes_p, nodes_c = set(all_graphs[v_p].nodes()), set(all_graphs[v_c].nodes())
        added_nodes = nodes_c - nodes_p

        edges_p, edges_c = set(all_graphs[v_p].edges()), set(all_graphs[v_c].edges())
        added_edges = edges_c - edges_p

        # Стрімінг подій генерації нових вузлів кіберзагроз
        for nid in list(added_nodes)[:15]:
            attrs = all_nodes[v_c].get(nid, {})
            node_evt = {
                'action': 'add_node',
                'id': nid,
                'name': attrs.get('name', nid),
                'obj_type': attrs.get('type', 'unknown'),
                'description': attrs.get('description', 'Опис атрибутів сутності відсутній у STIX-пакеті.').split('.')[0] + '.',
                'version': f"{v_c}"
            }
            yield format_sse(f"[+] Додано нову сутність: {node_evt['name']} ({node_evt['obj_type']})", 'evolution', graph_event=node_evt)
            time.sleep(0.06)

        # Стрімінг подій генерації нових зв'язків еволюції
        for u, v in list(added_edges)[:18]:
            rel_type = all_graphs[v_c][u][v].get('rel_type', 'related-to')
            edge_evt = {
                'action': 'add_edge',
                'source': u,
                'target': v,
                'source_name': all_nodes[v_c].get(u, {}).get('name', u),
                'target_name': all_nodes[v_c].get(v, {}).get('name', v),
                'rel_type': rel_type,
                'version': f"{v_c}"
            }
            yield format_sse(f"[link] Зв'язок еволюції: {edge_evt['source_name']} -> {rel_type} -> {edge_evt['target_name']}", 'evolution', graph_event=edge_evt)
            time.sleep(0.05)

        time.sleep(0.4)

    # --- КРОК 4. ФОРМУВАННЯ КАНДИДАТІВ ТА НАВЧАННЯ НЕЙРОМЕРЕЖІ ТGN ---
    yield format_sse(">>> Еволюційну хронологію успішно інтерпольовано. Перехід до математичного конвеєру TGN...", 'memory')

    new_edges_v17 = get_new_edges(all_graphs, from_version=16, to_version=17, global_node2idx=global_node2idx)
    existing_edges_v16 = set()
    for src_nid, dst_nid in all_graphs[16].edges():
        if src_nid in global_node2idx and dst_nid in global_node2idx:
            existing_edges_v16.add((global_node2idx[src_nid], global_node2idx[dst_nid]))

    eval_candidates, eval_labels = build_eval_candidates(
        new_edges=new_edges_v17, existing_edges=existing_edges_v16,
        num_nodes=cfg.GLOBAL_NUM_NODES, neg_ratio=5, seed=cfg.SEED
    )

    # Запуск навчання базової статичної моделі
    yield format_sse("Запуск розрахунків базової моделі TGN-Static (без динаміки топології)...", 'memory')
    static_feats = build_features(all_nodes, all_graphs, cfg, topology=False)
    static_train_snapshots = build_snapshot_data(all_nodes, all_graphs, static_feats, global_node2idx, cfg, versions=cfg.TRAIN_VERSIONS)
    static_test_snapshot   = build_snapshot_data(all_nodes, all_graphs, static_feats, global_node2idx, cfg, versions=[cfg.TEST_VERSION])[0]

    static_model = TGNWrapper(feat_dim=cfg.STATIC_DIM, cfg=cfg)
    try: static_model, _ = train_tgn(static_model, static_train_snapshots, cfg, "TGN-Static", memory_logger)
    except TypeError: static_model, _ = train_tgn(static_model, static_train_snapshots, cfg, "TGN-Static")
    for s_line in flush_queue(): yield s_line

    static_auc, static_ap = evaluate_model(static_model, static_train_snapshots, static_test_snapshot, eval_candidates, eval_labels, cfg)
    yield format_sse(f"Розрахунки TGN-Static завершено. Отримана метрика AUC: {static_auc:.5f}", 'memory', metrics={'static_auc': static_auc})

    # Запуск динамічної просторово-часової моделі
    yield format_sse("Запуск навчання графової моделі TGN-Topo з урахуванням еволюційних часових ознак...", 'memory')
    topo_feats = build_features(all_nodes, all_graphs, cfg, topology=True)
    topo_train_snapshots = build_snapshot_data(all_nodes, all_graphs, topo_feats, global_node2idx, cfg, versions=cfg.TRAIN_VERSIONS)
    topo_test_snapshot   = build_snapshot_data(all_nodes, all_graphs, topo_feats, global_node2idx, cfg, versions=[cfg.TEST_VERSION])[0]

    topo_model = TGNWrapper(feat_dim=cfg.TOPO_FULL_DIM, cfg=cfg)
    try: topo_model, _ = train_tgn(topo_model, topo_train_snapshots, cfg, "TGN-Topo", memory_logger)
    except TypeError: topo_model, _ = train_tgn(topo_model, topo_train_snapshots, cfg, "TGN-Topo")
    for s_line in flush_queue(): yield s_line

    topo_auc, topo_ap = evaluate_model(topo_model, topo_train_snapshots, topo_test_snapshot, eval_candidates, eval_labels, cfg)

    yield format_sse("Весь аналітичний конвеєр успішно виконано.", 'log', metrics={
        'static_auc': static_auc, 'topo_auc': topo_auc, 'topo_ap': topo_ap, 'evolution_status': 'Усі розрахунки завершено'
    })
    yield "data: " + json.dumps({'status': 'completed'}) + "\n\n"


# --- ПОВЕРНУТИЙ РОУТ СТРІМІНГУ ---
@app.route('/stream-pipeline')
def stream_pipeline():
    return Response(pipeline_stream_generator(), mimetype='text/event-stream')


if __name__ == '__main__':
    app.run(debug=True, port=5000)