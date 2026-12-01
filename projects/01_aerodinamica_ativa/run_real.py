"""Projeto 1 (checagem com DADOS REAIS) — quanto da vantagem da aero ativa depende do 'tamanho' do efeito X↔Z?

O modelo-base tem uma diferença X→Z enorme (354 vs 283 km/h de velocidade máxima). A telemetria real de
qualificação 2026 (TracingInsights) dá a velocidade máxima de cada pista; aqui:
  1) compara a velocidade máxima real com a do simulador em modo X e Z;
  2) reduz a amplitude do efeito (fator f) e mostra como o ganho da aero ativa encolhe.
"""
import json, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import make_track, Vehicle, simulate_lap, active_mode, simulate_active, realdata as rd, plotstyle as ps
from f1core.aero import WingModel
import dataclasses
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs_real"; OUT.mkdir(exist_ok=True)

@dataclass
class ScaledWing(WingModel):
    f: float = 1.0                     # 1 = modelo-base; 0 = sem diferença entre modos (fica no ponto médio)
    def cla(self, lam=None, theta_front=None, theta_rear=None):
        c, c0 = WingModel.cla(self, lam, theta_front, theta_rear), WingModel.cla(self, 0.5)
        return c0 + self.f * (c - c0)
    def cda(self, lam=None, theta_front=None, theta_rear=None):
        c, c0 = WingModel.cda(self, lam, theta_front, theta_rear), WingModel.cda(self, 0.5)
        return c0 + self.f * (c - c0)

# 1) velocidade máxima real por pista (volta de qualificação mais rápida, 2026)
real_vmax = {}
for ev in ["Australian", "Bahrain", "Japanese", "Italian", "Spanish", "Monaco", "Belgian", "Mexico City"]:
    try: real_vmax[ev] = float(rd.ti_fastest_lap_telemetry(f"{ev} Grand Prix", "Qualifying")["speed"].max() * 3.6)
    except Exception as e: print("pulou", ev, type(e).__name__)
base = Vehicle(); tr_fast = make_track("fast")
sim_vmax = {m: float(simulate_lap(tr_fast, base, lam=l)["v"].max() * 3.6) for m, l in (("X", 0.0), ("Z", 1.0))}

# 2) ganho vs amplitude do efeito
fs = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]; gains = []; vsp = []
lams = np.linspace(0, 1, 21)
for f in fs:
    v = dataclasses.replace(Vehicle(), wing=ScaledWing(f=f))
    fixed = min(simulate_lap(tr_fast, v, lam=l)["lap_time"] for l in lams)
    act = min(simulate_active(tr_fast, v, active_mode(tr_fast, R, L), tau=0.4)["lap_time"] for R in (120, 200, 300, 450) for L in (0, 50, 100))
    gains.append(fixed - act); vsp.append(float(simulate_lap(tr_fast, v, lam=0.0)["v"].max() * 3.6) - float(simulate_lap(tr_fast, v, lam=1.0)["v"].max() * 3.6))
    print(f"f={f:.2f}  Vmax(X)-Vmax(Z)={vsp[-1]:5.1f} km/h  ganho={gains[-1]:.2f} s")
res = dict(vmax_real_kmh={k: round(v, 1) for k, v in real_vmax.items()}, vmax_simulador_kmh={k: round(v, 1) for k, v in sim_vmax.items()},
           amplitude_f=fs, dVmax_XZ_kmh=[round(x, 1) for x in vsp], ganho_s=[round(float(x), 2) for x in gains])
(OUT / "resultados_real.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ev = list(real_vmax); ax[0].bar(ev, [real_vmax[e] for e in ev], color=ps.CYAN, label="real (qualificação 2026)")
ax[0].axhspan(sim_vmax["Z"], sim_vmax["X"], color=ps.RED, alpha=.25, label=f"simulador: modo Z → X ({sim_vmax['Z']:.0f}–{sim_vmax['X']:.0f} km/h)")
ax[0].set_ylim(240, 380); ax[0].set_ylabel("velocidade máxima [km/h]"); ax[0].tick_params(axis="x", rotation=30); ax[0].legend(fontsize=8); ax[0].set_title("Velocidade máxima: real × faixa do modelo")
ax[1].plot(vsp, gains, "o-", color=ps.RED); ax[1].set_xlabel("diferença de Vmax entre modo X e Z no modelo [km/h]"); ax[1].set_ylabel("ganho da aero ativa vs melhor fixo [s]")
ax[1].set_title("O ganho depende do tamanho do efeito X↔Z"); fig.tight_layout(); fig.savefig(OUT / "01_checagem_real.png"); plt.close(fig)
