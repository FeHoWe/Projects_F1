"""Projeto 3 — Simulador de tempo de volta (massa pontual) + estudo de otimização.

Modelo de veículo matemático: aerodinâmica (downforce/arrasto), aderência do pneu
(com sensibilidade à carga), potência, frenagem. Entrega: simulador validado,
visualizações (diagrama g-g, traço de velocidade, Δtempo) e estudo de otimização
de setup aerodinâmico por pista.
"""
import json, sys, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import make_track, Vehicle, simulate_lap
from f1core.lapsim import corner_speed_limit, max_tire_force
from f1core.aero import RHO, WingModel
from f1core import plotstyle as ps
import matplotlib.pyplot as plt
from scipy.optimize import minimize

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
G = 9.81
res = {"validacao": {}, "sensibilidade": {}, "otimizacao": {}}
tracks = {k: make_track(k) for k in ("fast", "twisty")}

# =============================================================== 1) VALIDAÇÃO
# (a) velocidade de curva numérica vs fórmula fechada (sem sensibilidade à carga)
veh0 = Vehicle(load_sens=0.0)
errs = []
for R in (30, 60, 120, 400):
    for cla in (0.0, 2.0, 4.0):
        v_num = float(corner_speed_limit(veh0, 1 / R, cla))
        den = 1 / R - veh0.mu * RHO * cla / (2 * veh0.mass)
        v_ana = min(np.sqrt(veh0.mu * G / den), veh0.v_max) if den > 0 else veh0.v_max
        errs.append(abs(v_num - v_ana) / v_ana)
res["validacao"]["vcurva_erro_rel_max"] = float(max(errs))
# (b) círculo perfeito: em regime, a elipse de atrito deve fechar com o arrasto:
#     (m v² κ)² + (D(v)/f_tração)² = F_max(N(v))²   (só o eixo traseiro traciona: f_tração = 0,55)
from scipy.optimize import brentq
from f1core.track import Track
R, n = 80.0, 400
th = np.linspace(0, 2 * np.pi, n, endpoint=False)
circ = Track("círculo", np.arange(n) * (2 * np.pi * R / n), np.full(n, 1 / R), R * np.cos(th), R * np.sin(th), 2 * np.pi * R / n)
r = simulate_lap(circ, veh0, lam=0.5)
cla_c, cda_c = veh0.wing.coefficients(0.5)
def ell(v):
    N_ = veh0.mass * G + 0.5 * RHO * cla_c * v * v
    D_ = 0.5 * RHO * cda_c * v * v + veh0.crr * N_
    return float(max_tire_force(veh0, N_)) ** 2 - (veh0.mass * v * v / R) ** 2 - (D_ / veh0.rear_load) ** 2
v_ref = brentq(ell, 5, 150)
res["validacao"]["circulo_erro_tempo_rel"] = float(abs(r["lap_time"] - 2 * np.pi * R / v_ref) / r["lap_time"])
res["validacao"]["circulo_v_kmh"] = float(v_ref * 3.6)
# (c) conservação de energia numa volta fechada: ∮F_roda ds = ∮arrasto ds
tr = tracks["fast"]; veh = Vehicle(); r = simulate_lap(tr, veh, lam=0.5)
w_drive = float(np.sum(r["f_wheel"]) * tr.ds); w_drag = float(np.sum(r["drag"]) * tr.ds)
res["validacao"]["balanco_energia_erro_rel"] = float(abs(w_drive - w_drag) / w_drag)
# (d) nunca excede a elipse de atrito
N = veh.mass * G + 0.5 * RHO * r["cla"] * r["v"] ** 2
f_long = r["f_wheel"]                      # força longitudinal nas rodas (tração +, frenagem −)
f_lat = veh.mass * r["a_lat"]
util = np.sqrt(f_long ** 2 + f_lat ** 2) / max_tire_force(veh, N)
res["validacao"]["uso_max_da_elipse_de_atrito"] = float(util.max())

# (e) convergência da discretização: tempo de volta e uso da elipse vs. passo ds
conv = {}
for ds_ in (20.0, 10.0, 5.0, 2.0, 1.0):
    t_ = make_track("fast", ds=ds_); r_ = simulate_lap(t_, veh, lam=0.5)
    N_ = veh.mass * G + 0.5 * RHO * r_["cla"] * r_["v"] ** 2
    u_ = np.sqrt(r_["f_wheel"] ** 2 + (veh.mass * r_["a_lat"]) ** 2) / max_tire_force(veh, N_)
    conv[str(int(ds_))] = dict(lap_s=round(r_["lap_time"], 4), uso_elipse_max=round(float(u_.max()), 4))
res["validacao"]["convergencia_ds"] = conv

# =============================================================== 2) g-g e traço
tr = tracks["fast"]; r = simulate_lap(tr, veh, lam=0.45)
a_long_g = (r["f_wheel"] - r["drag"]) / veh.mass / G     # aceleração líquida (g) c/ arrasto
a_long_g = r["a_long"] / G
a_lat_g = np.abs(r["a_lat"]) / G
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9))
sc = ax[0].scatter(a_lat_g, a_long_g, c=r["v"] * 3.6, s=7, cmap="viridis")
ax[0].set_xlabel("|aceleração lateral| [g]"); ax[0].set_ylabel("aceleração longitudinal [g]")
ax[0].set_title("Diagrama g-g da volta"); fig.colorbar(sc, ax=ax[0], label="km/h")
ax[1].plot(r["s"], r["v"] * 3.6, color=ps.CYAN)
ax[1].fill_between(r["s"], 0, np.where(r["a_long"] < -2, 360, 0), color=ps.RED, alpha=.18, label="frenagem forte")
ax[1].set_ylim(80, 350); ax[1].set_xlabel("distância [m]"); ax[1].set_ylabel("km/h"); ax[1].set_title(f"Traço de velocidade — {r['lap_time']:.2f} s"); ax[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "01_gg_e_velocidade.png"); plt.close(fig)
res["gg"] = dict(max_lat_g=float(a_lat_g.max()), max_brake_g=float(-a_long_g.min()), max_accel_g=float(a_long_g.max()),
                 vmax_kmh=float(r["v"].max() * 3.6), vmin_kmh=float(r["v"].min() * 3.6), lap_s=r["lap_time"])

# =============================================================== 3) SENSIBILIDADE
def perturbed(name, f):
    v = Vehicle(); w = WingModel()
    if name == "massa": v.mass *= f
    elif name == "potência": v.power *= f
    elif name == "aderência (μ)": v.mu *= f
    elif name == "downforce (ClA)": w.cla_body *= f; w.front_c0 *= f; w.front_c1 *= f; w.rear_c0 *= f; w.rear_c1 *= f
    elif name == "arrasto (CdA)": w.cda0 *= f; w.k_induced *= f
    elif name == "sens. à carga": v.load_sens *= f
    elif name == "resist. rolamento": v.crr *= f
    v.wing = w
    return v

params = ["massa", "potência", "aderência (μ)", "downforce (ClA)", "arrasto (CdA)", "sens. à carga", "resist. rolamento"]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
for ax, kind in zip(axs, ("fast", "twisty")):
    tr = tracks[kind]; lamk = 0.45 if kind == "fast" else 0.9
    base = simulate_lap(tr, Vehicle(), lam=lamk)["lap_time"]
    lo, hi = [], []
    for p in params:
        lo.append(simulate_lap(tr, perturbed(p, 0.95), lam=lamk)["lap_time"] - base)
        hi.append(simulate_lap(tr, perturbed(p, 1.05), lam=lamk)["lap_time"] - base)
    order = np.argsort([-max(abs(a), abs(b)) for a, b in zip(lo, hi)])
    for k, i in enumerate(order):
        ax.barh(k, lo[i], color=ps.CYAN); ax.barh(k, hi[i], color=ps.RED)
    ax.set_yticks(range(len(params)), [params[i] for i in order]); ax.invert_yaxis(); ax.axvline(0, color=ps.FG, lw=.8)
    ax.set_title(f"{tr.name}\nbase {base:.2f} s"); ax.set_xlabel("Δ tempo de volta [s]   (azul = −5 %, vermelho = +5 %)")
    res["sensibilidade"][kind] = {params[i]: dict(menos5=round(lo[i], 3), mais5=round(hi[i], 3)) for i in range(len(params))}
fig.tight_layout(); fig.savefig(OUT / "02_sensibilidade_tornado.png"); plt.close(fig)

# =============================================================== 4) OTIMIZAÇÃO DE SETUP
wing = WingModel()
def lap_of(theta, tr):
    tf, trr = np.clip(theta[0], 0, wing.front_theta_max), np.clip(theta[1], 0, wing.rear_theta_max)
    cla, cda = wing.coefficients(theta_front=tf, theta_rear=trr)
    return simulate_lap(tr, Vehicle(), cla=cla, cda=cda)["lap_time"]

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.9))
opt = {}
gf = np.linspace(0, wing.front_theta_max, 21); gr = np.linspace(0, wing.rear_theta_max, 21)
for ax, kind in zip(axs, ("fast", "twisty")):
    tr = tracks[kind]
    Z = np.array([[lap_of((a, b), tr) for a in gf] for b in gr])
    ib, ia = np.unravel_index(np.argmin(Z), Z.shape)
    sol = minimize(lap_of, x0=[gf[ia], gr[ib]], args=(tr,), method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-4))
    th_opt = np.clip(sol.x, [0, 0], [wing.front_theta_max, wing.rear_theta_max])
    cs = ax.contourf(gf, gr, Z - Z.min(), levels=14, cmap="magma_r")
    ax.plot(*th_opt, "o", color=ps.CYAN, ms=9, mec="white"); ax.set_title(f"{tr.name}\nótimo: flap diant. {th_opt[0]:.1f}°, tras. {th_opt[1]:.1f}° → {sol.fun:.2f} s")
    ax.set_xlabel("ângulo flap dianteiro [°]"); ax.set_ylabel("ângulo flap traseiro [°]"); ax.grid(False)
    fig.colorbar(cs, ax=ax, label="Δ vs. ótimo [s]")
    cla, cda = wing.coefficients(theta_front=th_opt[0], theta_rear=th_opt[1])
    opt[kind] = dict(theta_front=float(th_opt[0]), theta_rear=float(th_opt[1]), lap_s=float(sol.fun), cla=float(cla), cda=float(cda), L_D=float(cla / cda), th=th_opt)
fig.tight_layout(); fig.savefig(OUT / "03_otimizacao_setup.png"); plt.close(fig)

# setup trocado: quanto custa usar o setup "errado" em cada pista
cross = {}
for a in ("fast", "twisty"):
    for b in ("fast", "twisty"):
        cross[f"setup_{a}_na_pista_{b}"] = round(lap_of(opt[a]["th"], tracks[b]), 3)
res["otimizacao"] = {k: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "th"} for k, v in opt.items()}
res["otimizacao"]["cruzado"] = cross

# Δtempo acumulado entre os dois setups, na pista rápida
tr = tracks["fast"]
cl1, cd1 = wing.coefficients(theta_front=opt["fast"]["th"][0], theta_rear=opt["fast"]["th"][1])
cl2, cd2 = wing.coefficients(theta_front=opt["twisty"]["th"][0], theta_rear=opt["twisty"]["th"][1])
ra = simulate_lap(tr, Vehicle(), cla=cl1, cda=cd1); rb = simulate_lap(tr, Vehicle(), cla=cl2, cda=cd2)
fig, ax = plt.subplots(figsize=(11, 3.9))
ax.plot(tr.s, np.cumsum(rb["dt"]) - np.cumsum(ra["dt"]), color=ps.AMBER)
ax.axhline(0, color=ps.GREY, lw=.8); ax.set_xlabel("distância [m]"); ax.set_ylabel("Δ tempo acumulado [s]")
ax.set_title("Pista rápida: custo acumulado de usar o setup de pista travada (alto downforce)")
fig.tight_layout(); fig.savefig(OUT / "04_delta_tempo.png"); plt.close(fig)

(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res["validacao"], indent=2)); print(json.dumps(res["otimizacao"], indent=2, ensure_ascii=False)); print(res["gg"])
