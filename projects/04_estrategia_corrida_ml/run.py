"""Projeto 4 — Estratégia preditiva de corrida (Aprendizado de Máquina).

1) Modelo de tempo de volta (Random Forest vs XGBoost monotônico vs baselines),
   validado com validação cruzada agrupada por corrida (corrida inteira fora do treino).
2) Simulador de estratégias: usa o modelo para prever o tempo total de TODAS as
   estratégias de 1 e 2 paradas e escolher a de menor tempo previsto.
3) Validação: compara com a estratégia realmente ótima (verdade de campo) — "regret".

Uso:  python run.py                # dados sintéticos (padrão)
      python run.py --fastf1       # dados reais (requer internet + fastf1, ver README)
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data_synthetic as ds
from f1core import plotstyle as ps
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
N_LAPS = 57
COMP = ds.COMPOUNDS
COLORS = {"S": ps.RED, "M": ps.AMBER, "H": ps.GREY}
ap = argparse.ArgumentParser(); ap.add_argument("--fastf1", action="store_true"); args = ap.parse_args()

if args.fastf1:
    from fastf1_loader import load_races
    df = load_races([(2023, "Bahrain"), (2024, "Bahrain"), (2025, "Bahrain")])
    N_LAPS = int(df.lap.max()); SYNTH = False
else:
    df = ds.make_dataset(n_races=24); SYNTH = True
print("voltas:", len(df), "| corridas:", df.race.nunique())

# ------------------------------------------------------------------ features
def feats(c, age, lap, temp):
    c = np.asarray(c)
    age, lap, temp = (np.asarray(x, float) for x in (age, lap, temp))
    return np.column_stack([(c == "S"), (c == "M"), (c == "H"), age, lap, temp, age * (temp - 35.0)]).astype(float)
FEATS = ["is_S", "is_M", "is_H", "tyre_age", "lap", "track_temp", "age_x_temp"]
X = feats(df.compound, df.tyre_age, df.lap, df.track_temp); y = df.lap_time.values; groups = df.race.values

def poly_feats(Xf):
    """Ridge: idade, idade², idade·composto, volta, temperatura."""
    comp, age, lap, temp = Xf[:, :3], Xf[:, 3:4], Xf[:, 4:5], Xf[:, 5:6]
    return np.hstack([comp, comp * age, comp * age ** 2, lap, temp, Xf[:, 6:7]])

class Mean:                                          # baseline: média por composto
    def fit(self, X, y): self.m = [y[X[:, i] == 1].mean() for i in range(3)]; return self
    def predict(self, X): return X[:, :3] @ np.array(self.m)
class RidgePoly:
    def fit(self, X, y): self.r = Ridge(alpha=1.0).fit(poly_feats(X), y); return self
    def predict(self, X): return self.r.predict(poly_feats(X))

def make_models():
    return {
        "Média por composto": Mean(),
        "Ridge (polinomial)": RidgePoly(),
        "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=8, n_jobs=2, random_state=0),
        "XGBoost (monotônico)": XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8,
                                             colsample_bytree=0.9, monotone_constraints="(0,0,0,1,0,0,0)",
                                             n_jobs=2, random_state=0, verbosity=0),
    }

# ------------------------------------------------------------------ validação (validação cruzada por corrida)
logo = GroupKFold(n_splits=6); metrics = {k: dict(mae=[], r2=[]) for k in make_models()}
for tr, te in logo.split(X, y, groups):
    for name, m in make_models().items():
        m.fit(X[tr], y[tr]); p = m.predict(X[te])
        metrics[name]["mae"].append(mean_absolute_error(y[te], p)); metrics[name]["r2"].append(r2_score(y[te], p))
res = {"modelos": {k: dict(MAE_s=round(float(np.mean(v["mae"])), 4), R2=round(float(np.mean(v["r2"])), 4)) for k, v in metrics.items()}}
print(json.dumps(res["modelos"], indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
names = list(metrics); cols = [ps.GREY, ps.AMBER, ps.CYAN, ps.RED]
ax[0].bar(names, [np.mean(metrics[k]["mae"]) for k in names], color=cols); ax[0].set_ylabel("MAE [s]"); ax[0].set_title("Erro médio (validação cruzada por corrida)")
ax[1].bar(names, [np.mean(metrics[k]["r2"]) for k in names], color=cols); ax[1].set_ylabel("R²"); ax[1].set_title("R² (validação cruzada por corrida)")
for a in ax: a.tick_params(axis="x", rotation=18); a.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(OUT / "01_comparacao_modelos.png"); plt.close(fig)

# ------------------------------------------------------------------ modelos finais
models = make_models(); [m.fit(X, y) for m in models.values()]
max_age = {c: int(df[df.compound == c].tyre_age.max()) for c in COMP}
res["idade_maxima_observada"] = max_age

# curvas de degradação: verdade vs modelos (caminho lap = age + 10, T = 35 °C)
fig, axs = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
for ax, c in zip(axs, COMP):
    ages = np.arange(1, max_age[c] + 1); laps = np.minimum(ages + 10, N_LAPS)
    Xc = feats(np.full(len(ages), c), ages, laps, np.full(len(ages), 35.0))
    mask = df.compound == c
    ax.scatter(df[mask].tyre_age, df[mask].lap_time - (df[mask].lap - 1 - 10 * 0) * 0, s=2, color=ps.GRID, alpha=.5, label="dados")
    if SYNTH: ax.plot(ages, ds.true_lap_time(c, ages, laps, 35.0), color="white", lw=2.4, label="verdade")
    ax.plot(ages, models["Random Forest"].predict(Xc), color=ps.CYAN, label="Random Forest")
    ax.plot(ages, models["XGBoost (monotônico)"].predict(Xc), color=ps.RED, label="XGBoost monotônico")
    ax.set_title(f"Composto {c}"); ax.set_xlabel("idade do pneu [voltas]")
axs[0].set_ylabel("tempo de volta [s]"); axs[0].legend(fontsize=8); ax = axs[0]
fig.tight_layout(); fig.savefig(OUT / "02_curvas_degradacao.png"); plt.close(fig)

# ------------------------------------------------------------------ simulador de estratégias
def stint_sum_matrix(predict, temp):
    """St[c][a, b] = soma dos tempos previstos das voltas a+1..b com um pneu novo em a."""
    St = {}
    for c in COMP:
        M = np.full((N_LAPS + 1, N_LAPS + 1), np.inf)
        for a in range(N_LAPS):
            laps = np.arange(a + 1, N_LAPS + 1); ages = laps - a
            t = predict(c, ages, laps, temp)
            cs = np.cumsum(t)
            for b in range(a + 1, N_LAPS + 1):
                if b - a <= max_age[c]: M[a, b] = cs[b - a - 1]
        St[c] = M
    return St

def enumerate_strategies(St, pit_loss, min_stint=8, max_stops=2):
    out = []
    for c1, c2 in itertools.permutations(COMP, 2):
        for p in range(min_stint, N_LAPS - min_stint + 1):
            out.append((((c1, c2), (0, p, N_LAPS)), St[c1][0, p] + St[c2][p, N_LAPS] + pit_loss))
    if max_stops >= 2:
        for cs in itertools.product(COMP, repeat=3):
            if len(set(cs)) < 2: continue
            for p1 in range(min_stint, N_LAPS - 2 * min_stint + 1):
                for p2 in range(p1 + min_stint, N_LAPS - min_stint + 1):
                    t = St[cs[0]][0, p1] + St[cs[1]][p1, p2] + St[cs[2]][p2, N_LAPS] + 2 * pit_loss
                    out.append(((cs, (0, p1, p2, N_LAPS)), t))
    out = [(s, t) for s, t in out if np.isfinite(t)]
    return sorted(out, key=lambda z: z[1])

def eval_strategy(strat, St_true, pit_loss):
    cs, edges = strat
    return sum(St_true[c][a, b] for c, a, b in zip(cs, edges[:-1], edges[1:])) + pit_loss * (len(cs) - 1)

def label(strat):
    cs, e = strat
    return " → ".join(f"{c}({b - a})" for c, a, b in zip(cs, e[:-1], e[1:]))

pit_loss = ds.PIT_LOSS if SYNTH else 21.0
xgb = models["XGBoost (monotônico)"]; rf = models["Random Forest"]; rdg = models["Ridge (polinomial)"]
res["estrategia"] = {}
pred_of = lambda m: (lambda c, a, l, t: m.predict(feats(np.full(len(a), c), a, l, np.full(len(a), t))))

# ---- regret médio numa grade de temperaturas (só com verdade de campo)
if SYNTH:
    grid_T = [24, 27, 30, 33, 36, 39, 42, 45]
    reg = {k: [] for k in ("Ridge (polinomial)", "Random Forest", "XGBoost (monotônico)")}
    time_err = {k: [] for k in reg}
    for T in grid_T:
        St_t = stint_sum_matrix(lambda c, a, l, t: ds.true_lap_time(c, a, l, t), float(T))
        rk_true = enumerate_strategies(St_t, pit_loss)
        for name in reg:
            St_m = stint_sum_matrix(pred_of(models[name]), float(T))
            rk = enumerate_strategies(St_m, pit_loss)
            reg[name].append(eval_strategy(rk[0][0], St_t, pit_loss) - rk_true[0][1])
            time_err[name].append(rk[0][1] - eval_strategy(rk[0][0], St_t, pit_loss))
    res["regret_por_modelo"] = {k: dict(medio_s=round(float(np.mean(v)), 3), maximo_s=round(float(np.max(v)), 3),
                                        erro_previsao_tempo_total_medio_s=round(float(np.mean(time_err[k])), 2)) for k, v in reg.items()}
    print(json.dumps(res["regret_por_modelo"], indent=1))
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for k, c in zip(reg, [ps.AMBER, ps.CYAN, ps.RED]): ax.plot(grid_T, reg[k], "o-", color=c, label=k)
    ax.set_xlabel("temperatura da pista [°C]"); ax.set_ylabel("regret [s de corrida]"); ax.legend()
    ax.set_title("Quanto tempo se perde ao seguir a estratégia escolhida pelo modelo")
    fig.tight_layout(); fig.savefig(OUT / "05_regret.png"); plt.close(fig)

# ---- melhores estratégias previstas (XGBoost) em 3 temperaturas
temps = [26.0, 35.0, 44.0]
fig, axs = plt.subplots(len(temps), 1, figsize=(11, 8.6), sharex=True)
for ax, T in zip(axs, temps):
    St_x = stint_sum_matrix(pred_of(xgb), T)
    ranked = enumerate_strategies(St_x, pit_loss)
    top = ranked[:5]
    entry = dict(top5=[dict(estrategia=label(s), previsto_s=round(float(t), 2)) for s, t in top])
    if SYNTH:
        St_t = stint_sum_matrix(lambda c, a, l, t: ds.true_lap_time(c, a, l, t), T)
        rk_true = enumerate_strategies(St_t, pit_loss)
        entry.update(otima_verdadeira=label(rk_true[0][0]), tempo_otimo_verdadeiro_s=round(float(rk_true[0][1]), 2),
                     regret_xgb_s=round(float(eval_strategy(top[0][0], St_t, pit_loss) - rk_true[0][1]), 3))
    res["estrategia"][f"{int(T)}C"] = entry
    for k, (s, t) in enumerate(top):
        cs, e = s
        for c, a, b in zip(cs, e[:-1], e[1:]):
            ax.barh(k, b - a, left=a, color=COLORS[c], edgecolor=ps.BG, height=.7)
            ax.text((a + b) / 2, k, c, ha="center", va="center", fontsize=9, color="black", fontweight="bold")
        ax.text(N_LAPS + 0.8, k, f"{t:.1f} s", va="center", fontsize=9)
    ax.set_yticks(range(5), [f"#{i + 1}" for i in range(5)]); ax.invert_yaxis(); ax.set_xlim(0, N_LAPS + 8); ax.grid(axis="y", visible=False)
    ax.set_title(f"Pista a {int(T)} °C — 5 melhores estratégias previstas", fontsize=11)
axs[-1].set_xlabel("volta da corrida")
fig.tight_layout(); fig.savefig(OUT / "03_melhores_estrategias.png"); plt.close(fig)

# mapa de calor 1 parada (35 °C): composto inicial × volta do pit
pred35 = lambda c, a, l, t: xgb.predict(feats(np.full(len(a), c), a, l, np.full(len(a), t)))
St35 = stint_sum_matrix(pred35, 35.0)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
ps_ = np.arange(8, N_LAPS - 7)
pairs = [("S", "H"), ("M", "H"), ("H", "M")]
allv = np.array([[St35[c1][0, p] + St35[c2][p, N_LAPS] + pit_loss for p in ps_] for c1, c2 in pairs])
vmin = np.nanmin(allv[np.isfinite(allv)])
for ax, (c1, c2), v in zip(axs, pairs, allv):
    ax.plot(ps_, np.where(np.isfinite(v), v - vmin, np.nan), color=ps.CYAN); ax.set_title(f"{c1} → {c2}"); ax.set_xlabel("volta da parada")
axs[0].set_ylabel("Δ tempo de corrida vs. melhor [s]"); axs[0].set_ylim(-1, 40)
fig.suptitle("1 parada a 35 °C: custo de parar cedo/tarde", color=ps.FG, y=1.02)
fig.tight_layout(); fig.savefig(OUT / "04_janelas_de_pit.png", bbox_inches="tight"); plt.close(fig)

(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res["estrategia"], indent=1, ensure_ascii=False))
