"""Evaluate page: retrieval and answer quality per modality, routing matrix and ablations."""
from __future__ import annotations


from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLineEdit, QSplitter, QTableWidget, QTableWidgetItem,
    QWidget,
)

from ...core.evaluation import MODS, load_cases, ocr_ablation, retriever_ablation, run_eval
from ..kit.charts import BarChart, Heatmap
from ..kit.widgets import Card, PageHeader, StatCard, button, label, page_layout
from ..kit.worker import run_in_thread
from .library_page import bases, sample_library


def default_eval() -> str:
    for base in bases():
        p = base / "eval" / "sample_eval.jsonl"
        if p.exists():
            return str(p)
    return ""


class EvaluatePage(QWidget):
    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        lay = page_layout(self)
        lay.addWidget(PageHeader("Evaluate", "Labelled questions over all three modalities. Measures whether the "
                                             "right file is found, how the router behaves, and what the answer "
                                             "contains."))
        cfg = Card("true", padding=14)
        row = QHBoxLayout()
        row.addWidget(label("Eval set"))
        self.path = QLineEdit(default_eval())
        row.addWidget(self.path, 1)
        br = button("Browse", "text", icon="folder")
        br.clicked.connect(self._browse)
        row.addWidget(br)
        self.run_btn = button("Run evaluation", "filled", icon="play")
        self.run_btn.clicked.connect(self.run)
        row.addWidget(self.run_btn)
        self.abl_btn = button("Run ablations", "outlined", icon="flask")
        self.abl_btn.clicked.connect(self.ablate)
        row.addWidget(self.abl_btn)
        cfg.add(row)
        self.status = label("", "caption")
        cfg.add(self.status)
        lay.addWidget(cfg)
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.c_hit = StatCard("Hit@k", "-", "check", "right file in the top k")
        self.c_mrr = StatCard("MRR", "-", "trend")
        self.c_kw = StatCard("Answer keywords", "-", "sparkle", "expected facts in the answer")
        self.c_route = StatCard("Router", "-", "filter")
        for c in (self.c_hit, self.c_mrr, self.c_kw, self.c_route):
            stats.addWidget(c)
        lay.addLayout(stats)
        split = QSplitter(Qt.Vertical)
        charts = QWidget()
        ch = QHBoxLayout(charts)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(12)
        c1 = Card("true", padding=12)
        self.chart = BarChart("By modality", y_max=1.0, value_fmt=lambda v: f"{v:.2f}")
        self.chart.setMinimumHeight(220)
        c1.add(self.chart)
        ch.addWidget(c1, 3)
        c2 = Card("true", padding=12)
        self.heat = Heatmap("Router: expected (rows) → chosen (columns)")
        self.heat.setMinimumHeight(220)
        c2.add(self.heat)
        ch.addWidget(c2, 2)
        c3 = Card("true", padding=12)
        self.abl_chart = BarChart("Ablations (Hit@k)", y_max=1.0, value_fmt=lambda v: f"{v:.2f}")
        self.abl_chart.setMinimumHeight(220)
        c3.add(self.abl_chart)
        ch.addWidget(c3, 3)
        split.addWidget(charts)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Question", "Modality", "Routed", "Hit", "RR", "Keywords", "Top result"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        split.addWidget(self.table)
        split.setSizes([260, 380])
        lay.addWidget(split, 1)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Eval set", "", "JSON Lines (*.jsonl)")
        if p:
            self.path.setText(p)

    def _cases(self):
        try:
            return load_cases(self.path.text().strip())
        except Exception as e:
            self.shell.toast(f"Could not load eval set: {e}", "error")
            return None

    def run(self):
        cases = self._cases()
        if not cases:
            return
        if not self.engine.index.chunks:
            self.shell.toast("Index the library first (Library → Load sample library).", "warning")
            return
        self.run_btn.setEnabled(False)
        run_in_thread(lambda w: run_eval(self.engine, cases, None, w.progress.emit, w.stop_event),
                      on_result=self.show_report, on_error=self._fail,
                      on_progress=lambda i, n, m: self.status.setText(f"{i}/{n} · {m}"))

    def _fail(self, msg):
        self.run_btn.setEnabled(True)
        self.abl_btn.setEnabled(True)
        self.shell.toast(msg, "error")

    def show_report(self, rep):
        self.run_btn.setEnabled(True)
        a = rep.aggregate
        self.c_hit.set(f"{a['hit']:.2f}", f"k = {rep.k} · {a['n']} questions")
        self.c_mrr.set(f"{a['mrr']:.2f}")
        self.c_kw.set(f"{a['keyword_recall']:.2f}", f"context recall {a['context_recall']:.2f}")
        self.c_route.set(f"{a['misrouted']} misrouted", f"committed on {a['routing']:.0%} · else searched everything")
        mods = list(rep.per_modality)
        self.chart.set_data(mods, {"Hit@k": [rep.per_modality[m]["hit"] for m in mods],
                                   "MRR": [rep.per_modality[m]["mrr"] for m in mods],
                                   "Answer keywords": [rep.per_modality[m]["keyword_recall"] for m in mods]})
        cols = [*MODS, "any"]
        mat = [[rep.routing.get(m, {}).get(c, 0) for c in cols] for m in mods]
        self.heat.set_matrix(mat, mods, cols)
        self.table.setRowCount(0)
        for r in rep.results:
            i = self.table.rowCount()
            self.table.insertRow(i)
            for j, v in enumerate((r.question, r.modality, r.routed, "✓" if r.hit else "✗", f"{r.rr:.2f}",
                                   f"{r.keyword_recall:.2f}", r.top[0] if r.top else "-")):
                self.table.setItem(i, j, QTableWidgetItem(v))
        self.status.setText(f"Done · mean {a['ms']:.1f} ms per question (offline answer)")

    def ablate(self):
        cases = self._cases()
        lib = sample_library()
        if not cases or not self.engine.index.chunks:
            self.shell.toast("Index the library and pick an eval set first.", "warning")
            return
        self.abl_btn.setEnabled(False)
        self.status.setText("Running retriever and OCR ablations…")

        def job(_w):
            r = retriever_ablation(self.engine, cases)
            o = ocr_ablation(self.engine, cases, [str(lib)]) if lib else {}
            return r, o

        def done(res):
            r, o = res
            self.abl_btn.setEnabled(True)
            cats = list(r) + [f"image Qs {k}" for k in o]
            vals = [v["hit"] for v in r.values()] + [v["image_hit"] for v in o.values()]
            self.abl_chart.set_data(cats, {"Hit@k": vals})
            self.status.setText("Ablations: " + " · ".join(f"{k} {v['hit']:.2f}" for k, v in r.items()) +
                                (" · OCR: " + " vs ".join(f"{k} {v['image_hit']:.2f}" for k, v in o.items())
                                 if o else ""))

        run_in_thread(job, on_result=done, on_error=self._fail)
