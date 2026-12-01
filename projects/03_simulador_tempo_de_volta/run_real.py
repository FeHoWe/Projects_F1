"""Projeto 3 (DADOS REAIS) — calibra o simulador com a volta mais rápida de qualificação da F1 2026.

Pista = XY real da telemetria; velocidade real = alvo. Ajusta potência equivalente, atrito, ClA e CdA em
UMA pista (Melbourne) e testa, SEM reajustar, em outras pistas. Fonte: TracingInsights (testada);
openf1/fastf1 disponíveis em f1core.realdata (NÃO testadas).
    python run_real.py [--source tracinginsights|openf1|fastf1]
"""
import argparse, dataclasses, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import Vehicle, simulate_lap, realdata as rd, plotstyle as ps
from f1core.track import track_from_xy
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ap = argparse.ArgumentParser(); ap.add_argument("--source", default="tracinginsights"); args = ap.parse_args()
OUT = Path(__file__).parent / "outputs_real"; OUT.mkdir(exist_ok=True)
FIT = "Australian"; TESTS = ["Bahrain", "Japanese", "Italian", "Spanish", "Monaco"]

def get_tel(ev):
    if args.source == "tracinginsights": return rd.ti_fastest_lap_telemetry(f"{ev} Grand Prix", "Qualifying")
    if args.source == "fastf1": return rd.fastf1_fastest_lap_telemetry(2026, ev, "Q")
    raise SystemExit("para openf1 use rd.openf1_fastest_lap_telemetry(ano, país, nº do piloto) diretamente")

def prep(ev):
    tel = get_tel(ev); tr = track_from_xy(tel["x"], tel["y"], name=ev)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(tel["x"]), np.diff(tel["y"])))]      # distância pelo caminho XY (a "distance" da F1 é integrada da velocidade e deriva)
    sr = arc * tr.length / arc[-1]
    return dict(name=ev, tel=tel, track=tr, v_real=np.interp(tr.s, sr, tel["speed"]), T_real=tel["lap_time"])

def sim(p, d):
    veh = dataclasses.replace(Vehicle(), power=p[0] * 1e3)       # mu fixo: ClA e mu são quase intercambiáveis (não identificáveis juntos)
    return simulate_lap(d["track"], veh, cla=p[1], cda=p[2])

def resid(p, d):
    r = sim(p, d); return np.r_[(r["v"] - d["v_real"]) / 5.0, 3.0 * (r["lap_time"] - d["T_real"]) / d["T_real"] * 100]

P0 = np.array([600.0, 3.0, 1.4])                                       # padrão do portfólio (aero fixa ~média)
LO, HI = [300, 1.0, 0.6], [1200, 8.0, 2.5]
fit = prep(FIT); sol = least_squares(resid, P0, args=(fit,), bounds=(LO, HI), x_scale=[100, .5, .2], diff_step=1e-3)
P = sol.x; names = ["potência equiv. [kW]", "ClA [m²]", "CdA [m²]"]
res = {"fonte": args.source, "ajuste_em": FIT, "parametros_padrao": dict(zip(names, map(float, P0))), "parametros_calibrados": dict(zip(names, [round(float(x), 3) for x in P])), "pistas": {}}

def metrics(p, d):
    r = sim(p, d); return dict(T_sim=float(r["lap_time"]), T_real=float(d["T_real"]), erro_tempo_s=float(r["lap_time"] - d["T_real"]),
                               rmse_vel_kmh=float(np.sqrt(np.mean((r["v"] - d["v_real"]) ** 2)) * 3.6), vmax_sim=float(r["v"].max() * 3.6), vmax_real=float(d["v_real"].max() * 3.6)), r
data = {FIT: fit}
for ev in TESTS:
    try: data[ev] = prep(ev)
    except Exception as e: print("pulou", ev, type(e).__name__, str(e)[:60])
runs = {}
for ev, d in data.items():
    m0, r0 = metrics(P0, d); m1, r1 = metrics(P, d)
    refit = least_squares(resid, P, args=(d,), bounds=(LO, HI), x_scale=[100, .5, .2], diff_step=1e-3).x if ev != FIT else P
    m2, r2 = metrics(refit, d)
    res["pistas"][ev] = dict(comprimento_m=round(d["track"].length), raio_minimo_m=round(float(np.nanmin(d["track"].radius))), padrao=m0, calibrado_em_Melbourne=m1, reajustado_na_propria_pista=m2, parametros_reajustados=[round(float(x), 2) for x in refit])
    runs[ev] = (d, r0, r1, r2)
    tag = "AJUSTE" if ev == FIT else "TESTE "
    print(f"{tag} {ev:11s} real {m0['T_real']:.2f} | padrão {m0['T_sim']:.2f} ({m0['rmse_vel_kmh']:.0f} km/h RMSE) | calibrado {m1['T_sim']:.2f} ({m1['rmse_vel_kmh']:.0f} km/h) | reajustado {m2['T_sim']:.2f} ({m2['rmse_vel_kmh']:.0f})")

# ---------------------------------------------------- figuras
d, r0, r1, r2 = runs[FIT]; tr = d["track"]
fig, ax = plt.subplots(2, 1, figsize=(11, 6.8), gridspec_kw=dict(height_ratios=[2.2, 1]), sharex=True)
ax[0].plot(tr.s, d["v_real"] * 3.6, color="white", lw=2.4, label=f"real ({d['T_real']:.2f} s)")
ax[0].plot(tr.s, r0["v"] * 3.6, color=ps.GREY, lw=1.3, label=f"simulador padrão ({r0['lap_time']:.2f} s)")
ax[0].plot(tr.s, r1["v"] * 3.6, color=ps.RED, lw=1.6, label=f"calibrado ({r1['lap_time']:.2f} s)"); ax[0].set_ylabel("km/h"); ax[0].legend(fontsize=9)
ax[0].set_title(f"{FIT}: velocidade real (qualificação, {d['tel']['driver']}) × simulador")
ax[1].fill_between(tr.s, 0, np.abs(tr.kappa) * 1000, color=ps.CYAN, alpha=.5); ax[1].set_ylabel("|curvatura| [1/km]"); ax[1].set_xlabel("distância [m]")
fig.tight_layout(); fig.savefig(OUT / "01_velocidade_real_vs_sim.png"); plt.close(fig)

fig, axs = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 3.4))
for a_, (ev, (dd, _, r1_, _)) in zip(np.atleast_1d(axs), runs.items()):
    t = dd["track"]; pts = np.array([t.x, t.y]).T.reshape(-1, 1, 2); segs = np.concatenate([pts, np.roll(pts, -1, 0)], 1)
    lc = LineCollection(segs, cmap="viridis", linewidths=3); lc.set_array(dd["v_real"] * 3.6); a_.add_collection(lc); a_.autoscale(); a_.set_aspect("equal"); a_.axis("off")
    a_.set_title(f"{ev}\n{t.length / 1000:.2f} km", fontsize=10)
fig.suptitle("Pistas reconstruídas da telemetria real (cor = velocidade real)", color=ps.FG); fig.tight_layout(); fig.savefig(OUT / "02_pistas_reais.png"); plt.close(fig)

evs = list(runs); x = np.arange(len(evs)); w = 0.27
fig, ax = plt.subplots(figsize=(10, 4))
for k, (key, lab, col) in enumerate((("padrao", "padrão", ps.GREY), ("calibrado_em_Melbourne", "calibrado em Melbourne (sem reajuste)", ps.RED), ("reajustado_na_propria_pista", "reajustado na própria pista", ps.CYAN))):
    ax.bar(x + (k - 1) * w, [res["pistas"][e][key]["erro_tempo_s"] for e in evs], w, color=col, label=lab)
ax.axhline(0, color="white", lw=.8); ax.set_xticks(x, [e + (" (ajuste)" if e == FIT else "") for e in evs]); ax.set_ylabel("tempo simulado − real [s]"); ax.legend(fontsize=8)
ax.set_title("Erro do tempo de volta: calibrar em uma pista generaliza?"); fig.tight_layout(); fig.savefig(OUT / "03_generalizacao.png"); plt.close(fig)
(OUT / "resultados_real.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
