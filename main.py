"""Desktop GUI (PyQt5) for the QoS routing engine. Algorithms live in qos_core.py."""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QDoubleSpinBox, QSpinBox, QMessageBox
)

from qos_core import aco_find_path, ga_find_path, load_graph_and_demands, q_learning_path, total_cost

DATA_DIR = Path(__file__).resolve().parent
NODE_CSV = DATA_DIR / "NodeData.csv"
EDGE_CSV = DATA_DIR / "EdgeData.csv"
DEMAND_CSV = DATA_DIR / "DemandData.csv"



# =========================
# PyQt5 uygulaması
# =========================
class RoutingApp(QMainWindow):
    def __init__(self, node_csv=NODE_CSV, edge_csv=EDGE_CSV, demand_csv=DEMAND_CSV):
        super().__init__()
        self.setWindowTitle("QoS Çok Amaçlı Rotalama - Demand Entegrasyonu (CSV)")
        self.resize(1200, 750)

        # Graf ve talepler
        self.G, self.demands = load_graph_and_demands(node_csv, edge_csv, demand_csv)
        self.nodes = sorted(list(self.G.nodes()))
        self.S_default = self.nodes[0] if self.nodes else 0
        self.D_default = self.nodes[-1] if self.nodes else 0
        self.current_demand = 0.0  # Senaryodan gelen Mbps talebi

        # Layout
        self.pos = nx.spring_layout(self.G, seed=0)

        # UI
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        controls = QGridLayout()
        row = 0

        controls.addWidget(QLabel("Kaynak (S)"), row, 0)
        self.combo_S = QComboBox()
        for n in self.nodes:
            self.combo_S.addItem(str(n))
        self.combo_S.setCurrentText(str(self.S_default))
        controls.addWidget(self.combo_S, row, 1)
        row += 1

        controls.addWidget(QLabel("Hedef (D)"), row, 0)
        self.combo_D = QComboBox()
        for n in self.nodes:
            self.combo_D.addItem(str(n))
        self.combo_D.setCurrentText(str(self.D_default))
        controls.addWidget(self.combo_D, row, 1)
        row += 1

        controls.addWidget(QLabel("Senaryo (Demand)"), row, 0)
        self.combo_dem = QComboBox()
        for (s, d, b) in self.demands:
            self.combo_dem.addItem(f"{s}->{d} ({b:.0f} Mbps)")
        controls.addWidget(self.combo_dem, row, 1)
        row += 1

        self.btn_use_dem = QPushButton("Senaryodan S/D al")
        self.btn_use_dem.clicked.connect(self.on_use_demand)
        controls.addWidget(self.btn_use_dem, row, 0, 1, 2)
        row += 1

        controls.addWidget(QLabel("Algoritma"), row, 0)
        self.combo_algo = QComboBox()
        self.combo_algo.addItems(["GA", "Q-Learning", "ACO"])
        controls.addWidget(self.combo_algo, row, 1)
        row += 1

        # Ağırlıklar
        controls.addWidget(QLabel("Wdelay"), row, 0)
        self.spin_wd = QDoubleSpinBox()
        self.spin_wd.setRange(0.0, 1.0)
        self.spin_wd.setSingleStep(0.05)
        self.spin_wd.setValue(1/3)
        controls.addWidget(self.spin_wd, row, 1)
        row += 1

        controls.addWidget(QLabel("Wreliability"), row, 0)
        self.spin_wr = QDoubleSpinBox()
        self.spin_wr.setRange(0.0, 1.0)
        self.spin_wr.setSingleStep(0.05)
        self.spin_wr.setValue(1/3)
        controls.addWidget(self.spin_wr, row, 1)
        row += 1

        controls.addWidget(QLabel("Wresource"), row, 0)
        self.spin_wres = QDoubleSpinBox()
        self.spin_wres.setRange(0.0, 1.0)
        self.spin_wres.setSingleStep(0.05)
        self.spin_wres.setValue(1/3)
        controls.addWidget(self.spin_wres, row, 1)
        row += 1

        # Parametreler
        controls.addWidget(QLabel("GA generations"), row, 0)
        self.spin_gen = QSpinBox()
        self.spin_gen.setRange(10, 300)
        self.spin_gen.setValue(90)
        controls.addWidget(self.spin_gen, row, 1)
        row += 1

        controls.addWidget(QLabel("GA pop size"), row, 0)
        self.spin_pop = QSpinBox()
        self.spin_pop.setRange(10, 200)
        self.spin_pop.setValue(60)
        controls.addWidget(self.spin_pop, row, 1)
        row += 1

        controls.addWidget(QLabel("ACO ants"), row, 0)
        self.spin_ants = QSpinBox()
        self.spin_ants.setRange(10, 200)
        self.spin_ants.setValue(40)
        controls.addWidget(self.spin_ants, row, 1)
        row += 1

        controls.addWidget(QLabel("ACO iters"), row, 0)
        self.spin_iters = QSpinBox()
        self.spin_iters.setRange(10, 200)
        self.spin_iters.setValue(40)
        controls.addWidget(self.spin_iters, row, 1)
        row += 1

        controls.addWidget(QLabel("RL episodes"), row, 0)
        self.spin_eps = QSpinBox()
        self.spin_eps.setRange(1, 9999999)
        self.spin_eps.setValue(800)
        controls.addWidget(self.spin_eps, row, 1)
        row += 1

        controls.addWidget(QLabel("Demand (Mbps) [0 → senaryodan]"), row, 0)
        self.spin_B = QDoubleSpinBox()
        self.spin_B.setRange(0.0, 5000.0)
        self.spin_B.setDecimals(1)
        self.spin_B.setSingleStep(50.0)
        self.spin_B.setValue(0.0)
        self.spin_B.valueChanged.connect(self.update_demand_label)
        controls.addWidget(self.spin_B, row, 1)
        row += 1

        self.btn_calc = QPushButton("Hesapla")
        self.btn_calc.clicked.connect(self.on_calculate)
        controls.addWidget(self.btn_calc, row, 0, 1, 2)
        row += 1

        self.lbl_demand = QLabel("Demand: (senaryodan seçin)")
        controls.addWidget(self.lbl_demand, row, 0, 1, 2)
        row += 1

        self.lbl_result = QLabel("Sonuçlar burada gösterilecek")
        self.lbl_result.setWordWrap(True)
        controls.addWidget(self.lbl_result, row, 0, 2, 2)
        row += 2

        left = QWidget()
        left.setLayout(controls)
        main_layout.addWidget(left, stretch=0)

        # Sağ panel: çizim
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvas(self.fig)
        main_layout.addWidget(self.canvas, stretch=1)

        # İlk çizim (hesaplama yapılmadan)
        self.draw_graph()

    def weights(self):
        wd = self.spin_wd.value()
        wr = self.spin_wr.value()
        wres = self.spin_wres.value()
        s = wd + wr + wres
        if s == 0:
            QMessageBox.warning(self, "Uyarı", "Ağırlıkların toplamı 0 olamaz. Varsayılan 1/3 uygulanacak.")
            return (1/3, 1/3, 1/3)
        return (wd/s, wr/s, wres/s)

    def draw_graph(self, path = None, title = ""):
        self.ax.clear()
        # Tüm düğümler gri; kenarlar yarı saydam
        nx.draw_networkx_nodes(self.G, self.pos, ax=self.ax, node_size=77, node_color='lightgray')
        nx.draw_networkx_edges(self.G, self.pos, ax=self.ax, edge_color='lightgray', width=0.5, alpha=0.3)
        nx.draw_networkx_labels(self.G, self.pos, labels={n: str(n) for n in self.G.nodes()}, font_size=8, font_color="black", ax=self.ax)

        if path and len(path) > 1:
            path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
            if len(path) > 2:
                nx.draw_networkx_nodes(self.G, self.pos, nodelist=path[1:-1], ax=self.ax, node_size=100, node_color='orange')
            nx.draw_networkx_nodes(self.G, self.pos, nodelist=[path[0]], ax=self.ax, node_size=130, node_color='lightgreen')
            nx.draw_networkx_nodes(self.G, self.pos, nodelist=[path[-1]], ax=self.ax, node_size=130, node_color='deepskyblue')
            nx.draw_networkx_edges(self.G, self.pos, edgelist=path_edges, ax=self.ax, edge_color='red', width=2.5)

        self.ax.set_title(title)
        self.ax.set_axis_off()
        self.fig.tight_layout()
        self.canvas.draw()

    def on_use_demand(self):
        idx = self.combo_dem.currentIndex()
        if idx < 0 or idx >= len(self.demands):
            QMessageBox.warning(self, "Uyarı", "Senaryo seçimi geçersiz.")
            return
        s, d, b = self.demands[idx]
        self.combo_S.setCurrentText(str(s))
        self.combo_D.setCurrentText(str(d))
        self.current_demand = b  # demand değeri kaydedildi
        self.spin_B.setValue(b)
        self.lbl_demand.setText(f"Demand: {b:.1f} Mbps (senaryodan)")

        QMessageBox.information(self, "Bilgi", f"Senaryodan alındı: S={s}, D={d}, talep={b:.0f} Mbps")
        
    def update_demand_label(self, text):
        val = float(text)
        if val == 0.0:
            self.lbl_demand.setText("Demand: (senaryodan seçin)")
        else:
            self.lbl_demand.setText(f"Demand: {val:.1f} Mbps")


    def on_calculate(self):
        # S/D
        try:
            S = int(self.combo_S.currentText())
            D = int(self.combo_D.currentText())
        except Exception:
            QMessageBox.critical(self, "Hata", "S/D seçiminde sorun var.")
            return

        if S == D:
            QMessageBox.warning(self, "Uyarı", "Kaynak ve hedef farklı olmalı.")
            return

        # Ağırlıklar
        w = self.weights()

        # Algoritma seçimi
        algo = self.combo_algo.currentText()

        # Demand belirleme: spin_B > 0 ise onu kullan, değilse senaryodan gelen current_demand
        demand_used = self.spin_B.value() if self.spin_B.value() > 0.0 else self.current_demand
    
        # Yol bulma
        t0 = time.time()
        
        # Önce talebi karşılayan bir yol ara
        path, metrics = None, (0.0, 0.0, 0.0)
        
        if algo == "GA":
            path, metrics = ga_find_path(
                self.G, S, D, w=w,
                demand=demand_used,  # Demand parametresini ekleyin
                generations=self.spin_gen.value(),
                pop_size=self.spin_pop.value(),
                seed=0
            )
        elif algo == "ACO":
            path, metrics = aco_find_path(
                self.G, S, D, w=w,
                demand=demand_used,  # Demand parametresini ekleyin
                ants=self.spin_ants.value(),
                iters=self.spin_iters.value(),
                seed=0
            )
        else:  # Q-Learning
            path, metrics = q_learning_path(
                self.G, S, D,
                w=w,
                demand=demand_used,   # Talep parametresi
                episodes=self.spin_eps.value(), 
                alpha=0.5, 
                gamma=0.95, 
                epsilon=0.2, 
                seed=0
            )
    
        rt_alg = time.time() - t0
        d, rc, res = metrics
        cost = total_cost(d, rc, res, w)
        
        # Yol kapasite kontrolü
        capacity_txt = ""
        bandwidth_warning = False

        bw_values = []
        for i in range(len(path)-1):
            if self.G.has_edge(path[i], path[i+1]):
                bw_values.append(self.G.edges[path[i], path[i+1]].get('bandwidth', 0))
            else:
                # Kenar yoksa uyarı ver
                QMessageBox.warning(
                    self, "Kapasite Uyarısı",
                    f"UYARI: {path[i]} → {path[i+1]} arasında talebi karşılayan kenar bulunamadı!"
                )
                return

        if bw_values:
            min_bw = min(bw_values)
        else:
            min_bw = 0

        if demand_used > 0.0:
            if min_bw < demand_used:
                QMessageBox.warning(
                    self, "Kapasite Uyarısı",
                    f"UYARI: {S} → {D} arasında talebi karşılayan kenar bulunamadı!"
                )
                return
            else:
                capacity_txt = f"\n✓ Kapasite uygun: min bw={min_bw:.1f} Mbps, talep={demand_used:.1f} Mbps"

        # Çizim ve sonuç
        title = f"{algo} yolu"
        if bandwidth_warning:
            title += " ⚠️ (Talebi karşılamıyor)"

        self.draw_graph(path, title=title)

        result_text = (f"Algoritma={algo}, S={S}, D={D}\n"
                       f"Delay={d:.3f} ms, RelCost={rc:.4f}, ResCost={res:.4f}\n"
                       f"TotalCost={cost:.4f}, Runtime={rt_alg:.2f} s")

        if demand_used > 0.0:
            result_text += f"\nTalep: {demand_used:.1f} Mbps"

        result_text += f"{capacity_txt}"

        self.lbl_result.setText(result_text)


def main():
    app = QApplication(sys.argv)
    # Dosya adları aynı klasördeyse doğrudan çalışır
    win = RoutingApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()