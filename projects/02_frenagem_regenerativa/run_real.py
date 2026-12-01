"""Projeto 2 (DADOS REAIS) — quanta energia de frenagem existe de verdade? Telemetria real 2026 × modelo.

Energia cinética dissipada com o freio acionado (real, flag de freio da telemetria) vs a prevista pelo
simulador calibrado (Projeto 3). Compara com o teto de recuperação do modelo de ERS (8,5 MJ/volta).
É um UPPER BOUND real: parte da energia cinética perdida em frenagem vai para o arrasto, não para os freios.
"""
import dataclasses, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import Vehicle, simulate_lap, realdata as rd, plotstyle as ps
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs_real"; OUT.mkdir(exist_ok=True)
cal = json.load(open(Path(__file__).parents[1] / "03_simulador_tempo_de_volta" / "outputs_real" / "resultados_real.json"))
P = list(cal["parametros_calibrados"].values())
veh = dataclasses.replace(Vehicle(), power=P[0] * 1e3); M = veh.mass; CAP = 8.5

def brake_energy(v, ds, brake):
    dke = 0.5 * M * (v[:-1] ** 2 - v[1:] ** 2)                       # energia cinética perdida em cada passo
    return float(np.sum(np.where(brake[:-1] > 0.5, np.maximum(dke, 0), 0))) / 1e6

rows = {}
for ev in ["Australian", "Bahrain", "Japanese", "Italian", "Spanish", "Monaco", "Belgian", "Mexico City"]:
    try:
        tel = rd.ti_fastest_lap_telemetry(f"{ev} Grand Prix", "Qualifying"); tr, v, b = rd.track_and_traces(tel, name=ev)
    except Exception as e:
        print("pulou", ev, type(e).__name__); continue
    r = simulate_lap(tr, veh, cla=P[1], cda=P[2]); bs = (r["a_long"] < -4.0).astype(float)           # frenagem forte no simulador
    rows[ev] = dict(real_MJ=brake_energy(v, tr.ds, b), sim_MJ=brake_energy(r["v"], tr.ds, bs), real_pct_volta_freando=float(100 * b.mean()), sim_pct_volta_freando=float(100 * bs.mean()))
    print(ev, {k: round(x, 2) for k, x in rows[ev].items()})
evs = list(rows); x = np.arange(len(evs)); w = 0.38
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].bar(x - w / 2, [rows[e]["real_MJ"] for e in evs], w, color=ps.CYAN, label="real (freio acionado)"); ax[0].bar(x + w / 2, [rows[e]["sim_MJ"] for e in evs], w, color=ps.RED, label="simulador calibrado")
ax[0].axhline(CAP, color="white", ls="--", lw=1); ax[0].text(0, CAP + .2, "teto de recuperação do modelo (8,5 MJ)", fontsize=8, color="white")
ax[0].set_xticks(x, evs, rotation=30); ax[0].set_ylabel("energia cinética dissipada na frenagem [MJ/volta]"); ax[0].legend(fontsize=8); ax[0].set_title("Energia disponível para recuperar")
ax[1].bar(x - w / 2, [rows[e]["real_pct_volta_freando"] for e in evs], w, color=ps.CYAN); ax[1].bar(x + w / 2, [rows[e]["sim_pct_volta_freando"] for e in evs], w, color=ps.RED)
ax[1].set_xticks(x, evs, rotation=30); ax[1].set_ylabel("% da distância da volta freando"); ax[1].set_title("Tempo em frenagem")
fig.tight_layout(); fig.savefig(OUT / "01_energia_frenagem_real.png"); plt.close(fig)
(OUT / "resultados_real.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
