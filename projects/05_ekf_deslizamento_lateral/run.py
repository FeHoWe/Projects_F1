"""Projeto 5 — Estimação de estado: EKF para o ângulo de deslizamento lateral (β).

Cenário: slalom a 30 m/s perto do limite de aderência (até ~2 g, β ~3°), com
sensores ruidosos e com bias, e modelo interno do filtro IMPERFEITO (rigidez do
pneu −15 %, μ −8 %, massa +3 %, Iz +10 %). Compara quatro estimadores:
  • cinemático puro   — integra ay − vx·r (não usa pneu; DERIVA com o bias dos sensores)
  • malha aberta      — só o modelo de pneu errado (sem usar os sensores)
  • EKF dinâmico      — EKF clássico com o modelo de pneu como processo (sofre com o erro do pneu)
  • EKF de fusão      — processo cinemático + medida dinâmica de baixa confiança (a solução)
com Monte Carlo e validação contra a referência simulada. A sintonia do EKF de
fusão foi feita em OUTRA manobra (0,4 Hz, 0,07 rad) e testada no slalom abaixo.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vehicle_model import Car, simulate_truth, wrong_model
from ekf import EKF, FusionEKF
from f1core import plotstyle as ps
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
VX, T_END, DT_SIM, DT_S = 30.0, 24.0, 0.005, 0.01
car = Car(a=2.0, b=1.6)
t_sim = np.arange(0, T_END, DT_SIM)
delta_true = 0.09 * np.sin(2 * np.pi * 0.25 * t_sim) * np.clip(t_sim / 3, 0, 1)
x_true_sim = simulate_truth(car, VX, t_sim, delta_true)
sub = int(round(DT_S / DT_SIM))
t = t_sim[::sub]; delta = delta_true[::sub]; x_true = x_true_sim[::sub]
ay_true = np.array([car.ay(x_true[k], delta[k], VX) for k in range(len(t))])
beta_true = np.degrees(np.arctan2(x_true[:, 0], VX))


def run_once(seed, stiffness_err=0.15, nominal_bias=None):
    rng = np.random.default_rng(seed)
    bg = rng.normal(0, 0.006) if nominal_bias is None else nominal_bias[0]
    ba = rng.normal(0, 0.10) if nominal_bias is None else nominal_bias[1]
    r_meas = x_true[:, 1] + bg + rng.normal(0, 0.004, len(t))
    ay_meas = ay_true + ba + rng.normal(0, 0.2, len(t))
    delta_meas = delta + rng.normal(0, 0.0005, len(t))
    cf = wrong_model(car, stiffness_err=stiffness_err)
    # EKF
    ekf = EKF(cf, DT_S); xs, sig, nis = [], [], []
    for k in range(len(t)):
        nis.append(ekf.step(np.array([r_meas[k], ay_meas[k]]), delta_meas[k], VX))
        xs.append(ekf.x.copy()); sig.append(np.sqrt(np.diag(ekf.P)))
    xs, sig = np.array(xs), np.array(sig)
    # EKF de fusão
    fus = FusionEKF(cf, DT_S, q=(0.025, 1e-4, 1e-3), r_model=8.0); xf, sf, nf = [], [], []
    for k in range(len(t)):
        nf.append(fus.step(r_meas[k], ay_meas[k], delta_meas[k], VX)); xf.append(fus.x.copy()); sf.append(np.sqrt(np.diag(fus.P)))
    xf, sf = np.array(xf), np.array(sf)
    # cinemático: vy' = ay - vx r
    vy_k = np.concatenate([[0.0], np.cumsum((ay_meas - VX * r_meas)[:-1] * DT_S)])
    # malha aberta com modelo errado
    s = np.zeros(2); vy_o = []
    for k in range(len(t)):
        vy_o.append(s[0]); k1 = cf.deriv(s, delta_meas[k], VX); k2 = cf.deriv(s + DT_S * k1, delta_meas[k], VX); s = s + 0.5 * DT_S * (k1 + k2)
    beta = lambda vy: np.degrees(np.arctan2(vy, VX))
    return dict(ekf=beta(xs[:, 0]), fus=beta(xf[:, 0]), kin=beta(vy_k), open=beta(np.array(vy_o)),
                sig=np.degrees(sf[:, 0] / VX), bg_est=-xf[:, 1] * 0 + xf[:, 1], bg=bg, ba_est=xf[:, 2], ba=ba, nis=np.array(nf))

rmse = lambda e, k0=int(3 / DT_S): float(np.sqrt(np.mean((e[k0:] - beta_true[k0:]) ** 2)))   # ignora transitório de 3 s
res = {}

# ------------------------------------------------ 1) corrida exemplo
r = run_once(8)
res["exemplo"] = {k: round(rmse(r[k]), 3) for k in ("fus", "ekf", "kin", "open")}
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.2, 1.4]))
ax[0].plot(t, np.degrees(delta), color=ps.AMBER); ax[0].set_ylabel("esterçamento [°]"); ax[0].set_title("Manobra: slalom a 30 m/s")
ax[0].twinx().plot(t, ay_true / 9.81, color=ps.GREY, lw=1.2)
ax[1].plot(t, beta_true, color="white", lw=2.6, label="verdade (simulação)")
ax[1].plot(t, r["kin"], color=ps.AMBER, lw=1.3, label=f"cinemático (RMSE {res['exemplo']['kin']:.2f}°)")
ax[1].plot(t, r["open"], color=ps.GREY, lw=1.3, label=f"malha aberta (RMSE {res['exemplo']['open']:.2f}°)")
ax[1].plot(t, r["ekf"], color=ps.VIOLET, lw=1.2, label=f"EKF dinâmico (RMSE {res['exemplo']['ekf']:.2f}°)")
ax[1].plot(t, r["fus"], color=ps.RED, lw=1.9, label=f"EKF de fusão (RMSE {res['exemplo']['fus']:.2f}°)")
ax[1].set_ylabel("β [°]"); ax[1].legend(loc="best", fontsize=8); ax[1].set_title("Ângulo de deslizamento")
err = r["fus"] - beta_true
ax[2].plot(t, err, color=ps.RED); ax[2].fill_between(t, -3 * r["sig"], 3 * r["sig"], color=ps.RED, alpha=.15, label="±3σ do filtro")
ax[2].set_ylabel("erro do EKF de fusão [°]"); ax[2].set_xlabel("tempo [s]"); ax[2].legend(fontsize=9); ax[2].set_title("Erro e incerteza estimada (consistência)")
fig.tight_layout(); fig.savefig(OUT / "01_estimativa_beta.png"); plt.close(fig)
res["consistencia"] = dict(frac_erro_dentro_3sigma=round(float(np.mean(np.abs(err[300:]) <= 3 * r["sig"][300:])), 3),
                           NIS_medio=round(float(np.mean(r["nis"][300:])), 3), NIS_esperado=1.0)

# bias do giroscópio
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.plot(t, r["bg_est"], color=ps.CYAN, label="bias do giroscópio (estimado)"); ax.axhline(r["bg"], color=ps.CYAN, ls="--", lw=1, label="giroscópio (verdadeiro)")
ax2 = ax.twinx(); ax2.plot(t, r["ba_est"], color=ps.AMBER, label="bias do acelerômetro (estimado)"); ax2.axhline(r["ba"], color=ps.AMBER, ls="--", lw=1); ax2.grid(False)
ax.set_xlabel("tempo [s]"); ax.set_ylabel("giroscópio [rad/s]"); ax2.set_ylabel("acelerômetro [m/s²]"); ax.legend(loc="upper left", fontsize=8); ax.set_title("O EKF de fusão estima os biases dos sensores")
fig.tight_layout(); fig.savefig(OUT / "02_bias_giroscopio.png"); plt.close(fig)
res["biases"] = dict(giro_verdadeiro=round(r["bg"], 4), giro_estimado_final=round(float(r["bg_est"][-1]), 4), acel_verdadeiro=round(r["ba"], 3), acel_estimado_final=round(float(r["ba_est"][-1]), 3))

# ------------------------------------------------ 2) Monte Carlo
mc = {k: [] for k in ("fus", "ekf", "kin", "open")}; nis_mc = []
for seed in range(30):
    rr = run_once(100 + seed)
    for k in mc: mc[k].append(rmse(rr[k]))
    nis_mc.append(np.mean(rr["nis"][300:]))
res["monte_carlo_30"] = {k: dict(media=round(float(np.mean(v)), 3), desvio=round(float(np.std(v)), 3), pior=round(float(np.max(v)), 3)) for k, v in mc.items()}
res["monte_carlo_30"]["NIS_medio"] = round(float(np.mean(nis_mc)), 2)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
bp = ax.boxplot([mc["fus"], mc["ekf"], mc["open"], mc["kin"]], tick_labels=["EKF\nfusão", "EKF\ndinâmico", "malha\naberta", "cinemático"], patch_artist=True, medianprops=dict(color="white"))
for patch, c in zip(bp["boxes"], [ps.RED, ps.VIOLET, ps.GREY, ps.AMBER]): patch.set_facecolor(c); patch.set_alpha(.8)
ax.set_yscale("log")
ax.set_ylabel("RMSE de β [°]"); ax.set_title("Monte Carlo: 30 execuções (ruído e bias aleatórios)"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(OUT / "03_monte_carlo.png"); plt.close(fig)

# ------------------------------------------------ 3) robustez ao erro do modelo
errs = [0.0, 0.1, 0.2, 0.3, 0.4]
sens = {k: [] for k in ("fus", "ekf", "open")}
for e in errs:
    rs = [run_once(200 + s, stiffness_err=e) for s in range(8)]
    for k in sens: sens[k].append(float(np.mean([rmse(x[k]) for x in rs])))
kin_ref = float(np.mean(mc["kin"]))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(np.array(errs) * 100, sens["fus"], "o-", color=ps.RED, label="EKF de fusão"); ax.plot(np.array(errs) * 100, sens["ekf"], "o-", color=ps.VIOLET, label="EKF dinâmico"); ax.plot(np.array(errs) * 100, sens["open"], "o-", color=ps.GREY, label="malha aberta")
ax.axhline(kin_ref, color=ps.AMBER, ls="--", label="cinemático (não usa modelo)")
ax.set_xlabel("erro na rigidez do pneu no modelo do filtro [%]"); ax.set_ylabel("RMSE de β [°]"); ax.legend(); ax.set_title("Robustez a erro de modelagem")
fig.tight_layout(); fig.savefig(OUT / "04_robustez_modelo.png"); plt.close(fig)
res["robustez_rigidez"] = dict(erro_pct=[int(e * 100) for e in errs], fusao=[round(x, 3) for x in sens["fus"]], ekf_dinamico=[round(x, 3) for x in sens["ekf"]], malha_aberta=[round(x, 3) for x in sens["open"]], cinematico=round(kin_ref, 3))
res["manobra"] = dict(ay_max_g=round(float(np.abs(ay_true).max() / 9.81), 2), beta_max_graus=round(float(np.abs(beta_true).max()), 2))

(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
