"""Projeto 1 — Projeto e simulação de um sistema de aerodinâmica ativa.

Pergunta: por que carros de F1 precisam de aerodinâmica ativa?
Resposta numérica: o melhor ajuste fixo é um compromisso (downforce nas curvas
vs arrasto nas retas). Asas móveis (modo X nas retas, modo Z nas curvas) quebram
esse compromisso. Aqui quantificamos o ganho, incluindo o atraso do atuador.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import make_track, Vehicle, simulate_lap, active_mode, simulate_active
from f1core import plotstyle as ps
from f1core.aero import WingModel, RHO
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
TAU = 0.40          # s, tempo de resposta do atuador do flap
veh = Vehicle()
wing = veh.wing
res = {}

# ---------------------------------------------------------------- 1) mapa aero
lam = np.linspace(0, 1, 101)
cla, cda = wing.coefficients(lam)
thf, thr = wing.angles(lam)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].plot(lam, cla, color=ps.CYAN, label="ClA (downforce)")
ax[0].plot(lam, cda, color=ps.RED, label="CdA (arrasto)")
ax[0].set_xlabel("nível aero λ  (0 = modo X, 1 = modo Z)"); ax[0].set_ylabel("área-coeficiente [m²]")
ax[0].set_title("Coeficientes aerodinâmicos"); ax[0].legend()
ax[1].plot(lam, cla / cda, color=ps.AMBER)
ax[1].set_xlabel("nível aero λ"); ax[1].set_ylabel("L/D"); ax[1].set_title("Eficiência aerodinâmica")
ax[1].axvline(wing.rear_stall / wing.rear_theta_max, color=ps.GREY, ls="--"); ax[1].text(0.62, ax[1].get_ylim()[0] + .05, "início do estol", color=ps.GREY, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "01_mapa_aero.png"); plt.close(fig)
res["X"] = dict(lam=0, cla=float(wing.cla(0.0)), cda=float(wing.cda(0.0)))
res["Z"] = dict(lam=1, cla=float(wing.cla(1.0)), cda=float(wing.cda(1.0)))

# ------------------------------------------- 2) velocidade final e de curva
def top_speed(lam_):
    cl_, cd_ = wing.coefficients(lam_)
    from scipy.optimize import brentq
    f = lambda v: veh.power - (0.5 * RHO * cd_ * v ** 3 + veh.crr * (veh.mass * 9.81 + 0.5 * RHO * cl_ * v * v) * v)
    return min(brentq(f, 10, 200), veh.v_max)

from f1core.lapsim import corner_speed_limit
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].plot(lam, [top_speed(l) * 3.6 for l in lam], color=ps.RED)
ax[0].set_title("Velocidade máxima (potência = arrasto)"); ax[0].set_xlabel("λ"); ax[0].set_ylabel("km/h")
for R, c in [(60, ps.CYAN), (120, ps.AMBER), (300, ps.GREEN)]:
    vc = [float(corner_speed_limit(veh, 1.0 / R, wing.cla(l))) * 3.6 for l in lam]
    ax[1].plot(lam, vc, color=c, label=f"R = {R} m")
ax[1].set_title("Velocidade máxima em curva"); ax[1].set_xlabel("λ"); ax[1].set_ylabel("km/h"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "02_vmax_curva.png"); plt.close(fig)
res["top_speed_kmh"] = dict(X=top_speed(0) * 3.6, Z=top_speed(1) * 3.6)

# ------------------------------------------- 3) volta: fixo vs ativo
lams = np.linspace(0, 1, 41)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
res["tracks"] = {}
for ax, kind in zip(axs, ["fast", "twisty"]):
    tr = make_track(kind)
    lt = np.array([simulate_lap(tr, veh, lam=l)["lap_time"] for l in lams])
    ib = int(np.argmin(lt))
    # varredura da política ativa (com atraso do atuador)
    best = (1e9, None, None)
    grid = np.full((6, 5), np.nan)
    Rs = [120, 200, 300, 450, 700, 1200]; looks = [0, 50, 100, 200, 300]
    for a, R in enumerate(Rs):
        for b, L in enumerate(looks):
            T = simulate_active(tr, veh, active_mode(tr, R, L), tau=TAU)["lap_time"]
            grid[a, b] = T
            if T < best[0]: best = (T, R, L)
    ideal = min(simulate_active(tr, veh, active_mode(tr, R, L), tau=0)["lap_time"] for R in Rs for L in looks)
    ax.plot(lams, lt, color=ps.CYAN, label="ajuste fixo (λ constante)")
    ax.axhline(best[0], color=ps.RED, label=f"ativo c/ atraso {TAU:.1f} s")
    ax.axhline(ideal, color=ps.RED, ls=":", label="ativo sem atraso (τ=0, política binária)")
    ax.plot(lams[ib], lt[ib], "o", color=ps.AMBER, label=f"melhor fixo: λ={lams[ib]:.2f}")
    ax.set_title(tr.name); ax.set_xlabel("λ"); ax.set_ylabel("tempo de volta [s]"); ax.legend(fontsize=8)
    res["tracks"][kind] = dict(
        best_fixed_lam=float(lams[ib]), best_fixed_s=float(lt[ib]), lap_X=float(lt[0]), lap_Z=float(lt[-1]),
        active_s=float(best[0]), active_ideal_s=float(ideal), active_R=best[1], active_look=best[2],
        gain_vs_best_fixed_s=float(lt[ib] - best[0]), gain_ideal_s=float(lt[ib] - ideal))
    if kind == "fast":
        fast_grid, fast_Rs, fast_looks, fast_best = grid, Rs, looks, best
fig.tight_layout(); fig.savefig(OUT / "03_volta_fixo_vs_ativo.png"); plt.close(fig)

# ------------------------------------------- 4) heatmap da política (pista rápida)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
im = ax.imshow(fast_grid, cmap="magma_r", aspect="auto", origin="lower")
ax.set_xticks(range(len(fast_looks)), fast_looks); ax.set_yticks(range(len(fast_Rs)), fast_Rs)
ax.grid(False); ax.set_xlabel("antecedência (lookahead) [m]"); ax.set_ylabel("raio limite p/ modo Z [m]")
ax.set_title("Política ativa — tempo de volta [s] (pista rápida)")
for a in range(fast_grid.shape[0]):
    for b in range(fast_grid.shape[1]):
        ax.text(b, a, f"{fast_grid[a, b]:.2f}", ha="center", va="center", fontsize=8, color="white")
fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(OUT / "04_politica_heatmap.png"); plt.close(fig)

# ------------------------------------------- 5) mapa da pista + traço de velocidade
tr = make_track("fast")
r = simulate_active(tr, veh, active_mode(tr, fast_best[1], fast_best[2]), tau=TAU)
fixed = simulate_lap(tr, veh, lam=res["tracks"]["fast"]["best_fixed_lam"])
fig = plt.figure(figsize=(11, 7.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
ax0 = fig.add_subplot(gs[0, 0]); pts = np.array([tr.x, tr.y]).T.reshape(-1, 1, 2)
segs = np.concatenate([pts, np.roll(pts, -1, axis=0)], axis=1)
lc = LineCollection(segs, cmap="coolwarm", linewidths=4); lc.set_array(r["lam"]); ax0.add_collection(lc)
ax0.autoscale(); ax0.set_aspect("equal"); ax0.grid(False); ax0.set_xticks([]); ax0.set_yticks([])
ax0.set_title("Modo aero ao longo da pista (azul = X, vermelho = Z)")
ax1 = fig.add_subplot(gs[0, 1]); lc2 = LineCollection(segs, cmap="viridis", linewidths=4)
lc2.set_array(r["v"] * 3.6); ax1.add_collection(lc2); ax1.autoscale(); ax1.set_aspect("equal")
ax1.grid(False); ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_title("Velocidade [km/h]"); fig.colorbar(lc2, ax=ax1, fraction=.04)
ax2 = fig.add_subplot(gs[1, :])
ax2.plot(r["s"], r["v"] * 3.6, color=ps.RED, label=f"ativo ({r['lap_time']:.2f} s)")
ax2.plot(fixed["s"], fixed["v"] * 3.6, color=ps.CYAN, lw=1.4, label=f"melhor fixo ({fixed['lap_time']:.2f} s)")
ax2b = ax2.twinx(); ax2b.fill_between(r["s"], 0, r["lam"], color=ps.AMBER, alpha=.18, step="mid"); ax2b.set_ylim(0, 4); ax2b.set_yticks([]); ax2b.grid(False)
ax2.set_xlabel("distância [m]"); ax2.set_ylabel("km/h"); ax2.legend(loc="lower right"); ax2.set_title("Traço de velocidade (faixa âmbar = λ)")
fig.tight_layout(); fig.savefig(OUT / "05_mapa_e_velocidade.png"); plt.close(fig)

# ------------------------------------------- 6) robustez: sensibilidade ao atraso e generalização entre pistas
tr_f, tr_t = make_track("fast"), make_track("twisty")
def tune(tr):
    return min(((simulate_active(tr, veh, active_mode(tr, R, L), tau=TAU)["lap_time"], R, L) for R in Rs for L in looks))
pol = {"fast": tune(tr_f)[1:], "twisty": tune(tr_t)[1:]}
cross = {}
for a_, b_, trb in (("fast", "twisty", tr_t), ("twisty", "fast", tr_f)):
    R, L = pol[a_]; T = simulate_active(trb, veh, active_mode(trb, R, L), tau=TAU)["lap_time"]
    fixed_b = min(simulate_lap(trb, veh, lam=l)["lap_time"] for l in lams)
    cross[f"politica_de_{a_}_aplicada_em_{b_}"] = dict(R=R, look=L, active_s=float(T), best_fixed_s=float(fixed_b), gain_s=float(fixed_b - T))
res["generalizacao"] = cross
taus = [0.0, 0.2, 0.4, 0.8, 1.2]
res["sensibilidade_tau_fast"] = {str(t_): float(res["tracks"]["fast"]["best_fixed_s"] - min(simulate_active(tr_f, veh, active_mode(tr_f, R, L), tau=t_)["lap_time"] for R in (120, 200, 300, 450) for L in (0, 50, 100, 200))) for t_ in taus}
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot(taus, list(res["sensibilidade_tau_fast"].values()), "o-", color=ps.RED)
ax.set_xlabel("atraso do atuador τ [s]"); ax.set_ylabel("ganho vs melhor fixo [s]"); ax.set_title("O ganho da aero ativa depende do atuador (pista rápida)")
fig.tight_layout(); fig.savefig(OUT / "06_sensibilidade_atraso.png"); plt.close(fig)
(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
for k, v in res["tracks"].items():
    print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
print("top speed", res["top_speed_kmh"]); print(res["generalizacao"]); print(res["sensibilidade_tau_fast"])
