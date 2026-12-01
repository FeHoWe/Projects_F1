"""Projeto 2 — Modelo de frenagem regenerativa e recuperação de energia (MGU-K).

Pergunta: como a energia cinética vira energia elétrica e é reutilizada?
Simula ao longo de uma volta: recuperação na frenagem, estado de carga (SoC) da
bateria e implantação. Compara estratégias de uso da energia (mesma energia/volta)
e mostra onde cada MJ rende mais tempo de volta.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ers_model import ErsParams, run, sensitivity, MJ
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import make_track, Vehicle
from f1core import plotstyle as ps
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
veh = Vehicle(); LAM = 0.5
res = {}


def neutral_scale(track, ers, shape_u):
    """Maior escala s∈[0,1] tal que energia gasta ≤ energia recuperada (volta neutra)."""
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        r = run(track, veh, ers, shape_u * mid, LAM)
        if r["e_short"] <= 1e3 and r["soc_periodic_err"] >= -2e3: lo = mid
        else: hi = mid
    return lo


def optimize_allocation(track, ers, block_m=50.0):
    """Alocação ótima por programação linear (LP) + verificação por simulação.

    1) mede, por bloco de pista, o ganho de tempo g_b (s) e o custo de energia c_b (J)
       de implantar a potência máxima naquele bloco (sensibilidade por simulação);
    2) resolve  max Σ g_b u_b  sujeito a: SoC dentro da janela da bateria em todos os
       pontos (com descarte de regeneração quando cheia) e volta neutra em energia;
    3) simula de verdade e reduz a escala até a volta ficar periódica e sem falta de energia.
    Como a linearização é aproximada, testa LPs com janelas de bateria menores
    (qualquer solução viável numa janela menor também é viável numa maior) e fica
    com a que dá o melhor tempo simulado.
    """
    from scipy.optimize import linprog
    base = run(track, veh, ers, np.zeros(track.n), LAM)
    block, nb, g, c = sensitivity(track, veh, ers, np.zeros(track.n), block_m, LAM)
    chg = np.array([base["p_chg"][i * block:(i + 1) * block] @ base["dt"][i * block:(i + 1) * block] for i in range(nb)])
    cum_chg = np.cumsum(chg)
    ratio = np.where(c > 1e-3 * MJ, g / np.maximum(c, 1e-9), 0.0)
    tri = np.tril(np.ones((nb, nb)))
    one = np.ones((nb, 1))
    best = (1e9, None)
    for cap_try in sorted({x for x in (0.5, 1, 1.5, 2, 3, 4, 6, 8) if x <= ers.cap_mj} | {ers.cap_mj}):
        cap = cap_try * MJ * 0.92
        # variáveis: u (nb), w (nb: regeneração descartada com bateria cheia), SoC0
        A = np.block([[tri * c[None, :], tri, -one],            # SoC_j >= 0
                      [-tri * c[None, :], -tri, one],           # SoC_j <= cap
                      [c[None, :], np.ones((1, nb)), np.zeros((1, 1))]])   # laço neutro
        bub = np.concatenate([cum_chg, cap - cum_chg, [chg.sum()]])
        obj = np.concatenate([-g, np.zeros(nb + 1)])
        bounds = [(0, 1)] * nb + [(0, float(x)) for x in chg] + [(0, cap)]
        sol = linprog(obj, A_ub=A, b_ub=bub, bounds=bounds, method="highs")
        if not sol.success: continue
        u = np.zeros(track.n)
        for i in range(nb): u[i * block:(i + 1) * block] = sol.x[i]
        lo, hi = 0.0, 1.0                                   # escala p/ neutralidade real
        for _ in range(20):
            mid = 0.5 * (lo + hi); r = run(track, veh, ers, u * mid, LAM)
            if r["e_short"] <= 1e3 and r["soc_periodic_err"] >= -2e3: lo = mid
            else: hi = mid
        T = run(track, veh, ers, u * lo, LAM)["lap_time"]
        if T < best[0]: best = (T, u * lo)
    return (best[1] if best[1] is not None else np.zeros(track.n)), ratio, block


ers = ErsParams()


def evaluate(track, ers, name_prefix=""):
    out = {}
    base = run(track, veh, ers, np.zeros(track.n), LAM)
    out["ICE (sem ERS)"] = base
    s = neutral_scale(track, ers, np.ones(track.n))
    out["Uniforme (volta neutra)"] = run(track, veh, ers, np.ones(track.n) * s, LAM)
    # ingênua: implantação máxima desde a linha de chegada até acabar a energia
    u = np.zeros(track.n)
    budget = float(np.sum(base["p_chg"] * base["dt"]))   # energia que seria recuperada
    r = run(track, veh, ers, np.ones(track.n), LAM)
    cum = np.cumsum(r["p_dis"] * r["dt"]); k = int(np.searchsorted(cum, budget)); u[:k] = 1.0
    out["Ingênua (tudo no início)"] = run(track, veh, ers, u, LAM)
    uopt, ratio, block = optimize_allocation(track, ers)
    out["Otimizada (s/MJ)"] = run(track, veh, ers, uopt, LAM)
    return out, uopt, ratio, block


# ------------------------------------------------------------- pista rápida
tr = make_track("fast")
strategies, uopt, ratio, block = evaluate(tr, ers)
base_t = strategies["ICE (sem ERS)"]["lap_time"]
res["fast"] = {k: dict(lap_s=round(v["lap_time"], 3), gain_s=round(base_t - v["lap_time"], 3),
                       recuperada_armazenada_MJ=round(v["e_in"] / MJ, 3), deploy_MJ=round(v["e_out"] / MJ, 3),
                       soc_swing_MJ=round(v["soc_swing"] / MJ, 3),
                       desperdicio_MJ=round(v["e_waste"] / MJ, 3), deploy_nao_atendida_MJ=round(v["e_short"] / MJ, 3)) for k, v in strategies.items()}

# Fig 1: tempos por estratégia
fig, ax = plt.subplots(figsize=(9, 4.3))
names = list(strategies); times = [strategies[k]["lap_time"] for k in names]
bars = ax.barh(names, [base_t - t for t in times], color=[ps.GREY, ps.CYAN, ps.AMBER, ps.RED])
for b, t in zip(bars, times): ax.text(b.get_width() + .03, b.get_y() + b.get_height() / 2, f"{t:.2f} s", va="center", fontsize=10)
ax.set_xlabel("ganho vs. sem ERS [s]"); ax.set_title("Volta neutra em energia: onde gastar faz diferença"); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(base_t - t for t in times) * 1.25)
fig.tight_layout(); fig.savefig(OUT / "01_estrategias.png"); plt.close(fig)

# Fig 2: potência e SoC ao longo da volta (estratégia otimizada)
r = strategies["Otimizada (s/MJ)"]
soc = r["soc"] / (ers.cap_mj * MJ) * 100
fig, ax = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
ax[0].plot(r["s"], r["v"] * 3.6, color=ps.CYAN); ax[0].set_ylabel("km/h"); ax[0].set_title("Velocidade")
ax[1].fill_between(r["s"], 0, r["p_ers"] / 1e3, color=ps.RED, step="mid", label="implantação (MGU-K → rodas)")
ax[1].fill_between(r["s"], 0, -r["p_reg"] / 1e3, color=ps.GREEN, step="mid", label="recuperação (frenagem)")
ax[1].set_ylabel("kW"); ax[1].legend(loc="lower right", fontsize=9); ax[1].set_title("Potência do MGU-K")
ax[2].plot(r["s"], soc, color=ps.AMBER); ax[2].set_ylabel("SoC [% da janela]"); ax[2].set_xlabel("distância [m]")
ax[2].set_title("Estado de carga da bateria"); ax[2].set_ylim(0, 100)
fig.tight_layout(); fig.savefig(OUT / "02_potencia_e_soc.png"); plt.close(fig)

# Fig 3: mapa da pista com zonas de recuperação e implantação
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.plot(np.r_[tr.x, tr.x[0]], np.r_[tr.y, tr.y[0]], color=ps.GRID, lw=7, solid_capstyle="round")
for arr, col, lab in [(r["p_ers"] > 1e3, ps.RED, "implantação"), (r["p_reg"] > 1e3, ps.GREEN, "recuperação")]:
    xs = np.where(arr, tr.x, np.nan); ys = np.where(arr, tr.y, np.nan)
    ax.plot(xs, ys, color=col, lw=4, label=lab)
ax.set_aspect("equal"); ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower center", ncol=2)
ax.set_title("Onde a energia é recuperada e implantada"); fig.tight_layout(); fig.savefig(OUT / "03_mapa_energia.png"); plt.close(fig)

# Fig 4: valor marginal (s/MJ) por trecho
fig, ax = plt.subplots(figsize=(11, 3.8))
xb = (np.arange(len(ratio)) * block + block / 2) * tr.ds
ax.bar(xb, ratio, width=block * tr.ds * 0.9, color=[ps.RED if uopt[min(i * block, tr.n - 1)] > 0 else ps.GREY for i in range(len(ratio))])
ax.set_xlabel("distância [m]"); ax.set_ylabel("s poupados por MJ"); ax.set_title("Valor marginal da implantação (vermelho = trechos escolhidos)")
fig.tight_layout(); fig.savefig(OUT / "04_valor_marginal.png"); plt.close(fig)

# --------------------------------------------------------- sensibilidade
caps = [1, 2, 4, 8]; kws = [120e3, 250e3, 350e3, 500e3]
gain_cap, gain_k = [], []
for c in caps:
    e = ErsParams(cap_mj=c); _s, u2, _r, _b = evaluate(tr, e); gain_cap.append(base_t - _s["Otimizada (s/MJ)"]["lap_time"])
for kw in kws:
    e = ErsParams(k_max=kw); _s, u2, _r, _b = evaluate(tr, e); gain_k.append(base_t - _s["Otimizada (s/MJ)"]["lap_time"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(caps, gain_cap, "o-", color=ps.CYAN); ax[0].set_xlabel("janela útil da bateria [MJ]"); ax[0].set_ylabel("ganho [s/volta]"); ax[0].set_title("Sensibilidade: tamanho da bateria")
ax[1].plot(np.array(kws) / 1e3, gain_k, "o-", color=ps.AMBER); ax[1].set_xlabel("potência do MGU-K [kW]"); ax[1].set_title("Sensibilidade: potência do MGU-K")
fig.tight_layout(); fig.savefig(OUT / "05_sensibilidade.png"); plt.close(fig)
res["sensibilidade"] = dict(cap_mj=dict(zip(map(str, caps), np.round(gain_cap, 3).tolist())),
                            k_kw=dict(zip(map(str, [int(k / 1e3) for k in kws]), np.round(gain_k, 3).tolist())))

# --------------------------------------------------------- eficiência
eta_rt = ers.eff_k * ers.eff_in * ers.eff_out * ers.eff_k
res["eficiencia_ida_e_volta"] = round(eta_rt, 3)
r = strategies["Otimizada (s/MJ)"]
res["otima"] = dict(recuperacao_armazenada_MJ=round(r["e_in"] / MJ, 2), implantacao_MJ=round(r["e_out"] / MJ, 2),
                    limite_recuperacao_ativo=r["recovery_cap_binding"], oscilacao_soc_MJ=round(r["soc_swing"] / MJ, 2))

# pista travada (resumo)
tw = make_track("twisty"); st, _u, _r, _b = evaluate(tw, ers); bt = st["ICE (sem ERS)"]["lap_time"]
res["twisty"] = {k: dict(lap_s=round(v["lap_time"], 3), gain_s=round(bt - v["lap_time"], 3)) for k, v in st.items()}
(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res, indent=2, ensure_ascii=False))
