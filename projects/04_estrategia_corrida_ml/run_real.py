"""Projeto 4 (versão DADOS REAIS) — degradação de pneu e estratégia com voltas reais da F1 2026.

Fonte padrão: TracingInsights (testada). Alternativas: --source openf1 | fastf1 (NÃO testadas aqui).
    python run_real.py                 # todas as corridas 2026 disponíveis
    python run_real.py --source openf1 --events "Brazil,Australia"
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import realdata as rd, plotstyle as ps
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

ap = argparse.ArgumentParser(); ap.add_argument("--source", default="tracinginsights"); ap.add_argument("--events", default=""); ap.add_argument("--year", type=int, default=2026)
args = ap.parse_args()
OUT = Path(__file__).parent / "outputs_real"; OUT.mkdir(exist_ok=True)
EVENTS = [e.strip() for e in args.events.split(",") if e.strip()] or ["Australian", "Chinese", "Japanese", "Bahrain", "Miami", "Canadian", "Monaco", "Spanish", "Austrian", "British",
          "Belgian", "Hungarian", "Dutch", "Italian", "Azerbaijan", "Singapore", "United States", "Mexico City", "São Paulo", "Las Vegas", "Qatar"]
COL = {"SOFT": ps.RED, "MEDIUM": ps.AMBER, "HARD": ps.GREY}

# ----------------------------------------------------------------- carga (qualquer fonte)
frames, srcs = [], set()
for e in EVENTS:
    try:
        if args.source == "tracinginsights": d, s = rd.ti_laps(f"{e} Grand Prix" if not e.endswith("Prix") else e, "Race", args.year), "tracinginsights"
        else: d, s = rd.load_laps(e, args.year, "Race", sources=(args.source,), country=e, gp=e)
        if len(d): frames.append(d); srcs.add(s)
    except Exception as ex:
        print("pulou", e, type(ex).__name__, str(ex)[:60])
raw = pd.concat(frames, ignore_index=True); print("voltas brutas:", len(raw), "| corridas:", raw.race.nunique())
n_total_laps = raw.groupby("race").lap.max()

# ----------------------------------------------------------------- limpeza + normalização de ritmo
df = raw[raw.valid & raw.compound.isin(COL) & raw.tyre_age.notna() & raw.track_temp.notna()].copy()
df["pace"] = df.groupby(["race", "team"]).time_s.transform(lambda s: s.quantile(0.2))        # ritmo base da equipe naquela corrida
df = df[df.time_s < 1.07 * df.groupby("race").time_s.transform("median")]                    # remove voltas lentas (tráfego/problemas)
df["y"] = df.time_s - df.pace; df = df[df.y.between(-1.5, 8)]
df["lapfrac"] = df.lap / df.race.map(n_total_laps)
df["age_x_temp"] = df.tyre_age * (df.track_temp - df.track_temp.mean())
print("voltas limpas:", len(df), "| corridas:", df.race.nunique())

def feats(d):
    c = d.compound.values
    return np.column_stack([c == "SOFT", c == "MEDIUM", c == "HARD", d.tyre_age, d.lapfrac, d.track_temp, d.age_x_temp]).astype(float)
X, y, g = feats(df), df.y.values, df.race.values

class Mean:
    def fit(s, X, y): s.m = np.array([y[X[:, i] == 1].mean() if (X[:, i] == 1).any() else y.mean() for i in range(3)]); return s
    def predict(s, X): return X[:, :3] @ s.m
class RidgePoly:
    def fit(s, X, y): s.r = Ridge(alpha=3.0).fit(s.f(X), y); return s
    def f(s, X): c, a = X[:, :3], X[:, 3:4]; return np.hstack([c, c * a, c * a ** 2 / 30, X[:, 4:5], X[:, 5:6], X[:, 6:7]])
    def predict(s, X): return s.r.predict(s.f(X))
def XGB():
    return XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, monotone_constraints="(0,0,0,1,0,0,0)", random_state=0, n_jobs=4)
MODELS = {"média por composto": Mean, "Ridge (idade²)": RidgePoly, "Random Forest": lambda: RandomForestRegressor(250, min_samples_leaf=10, n_jobs=4, random_state=0), "XGBoost monotônico": XGB}

cv = GroupKFold(n_splits=6); res = {"fonte": sorted(srcs), "corridas": int(df.race.nunique()), "voltas_limpas": int(len(df)), "ano": args.year, "cv_mae_s": {}}
oof = {k: np.zeros(len(df)) for k in MODELS}
for tr, te in cv.split(X, y, g):
    for k, M in MODELS.items(): oof[k][te] = M().fit(X[tr], y[tr]).predict(X[te])
for k in MODELS: res["cv_mae_s"][k] = round(float(mean_absolute_error(y, oof[k])), 3)
print(res["cv_mae_s"])

# ----------------------------------------------------------------- perda de pit real
pit = raw[raw.pit_in | raw.pit_out].copy()
base = raw[raw.valid].groupby(["race", "team"]).time_s.quantile(0.2).rename("base")
pit = pit.join(base, on=["race", "team"]); pit["extra"] = pit.time_s - pit.base
pit = pit[(pit.status == "1") & pit.extra.between(0, 60)]
loss = float(pit.groupby("race").extra.sum().div(pit.groupby("race").size()).median() * 2)   # in-lap + out-lap
res["perda_pit_s"] = round(loss, 1); print("perda de pit ≈", loss)

# ----------------------------------------------------------------- curvas de degradação (modelo final)
final = RidgePoly().fit(X, y); xg = XGB().fit(X, y); T0 = df.track_temp.mean()
ages = np.arange(1, 36)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for c in COL:
    d = df[df.compound == c]
    if len(d) < 30: continue
    ax[0].scatter(d.tyre_age + np.random.default_rng(0).uniform(-.2, .2, len(d)), d.y, s=4, alpha=.12, color=COL[c])
    q = d.groupby("tyre_age").y.median(); ax[0].plot(q.index, q.values, color=COL[c], lw=2, label=f"{c} (n={len(d)})")
ax[0].set_xlim(0, 40); ax[0].set_ylim(-1, 5); ax[0].set_xlabel("idade do pneu [voltas]"); ax[0].set_ylabel("tempo − ritmo base da equipe [s]"); ax[0].legend(); ax[0].set_title("Dados brutos (inclui queima de combustível e evolução da pista)", fontsize=10)
for c in COL:
    if (df.compound == c).sum() < 30: continue
    Xc = feats(pd.DataFrame(dict(compound=c, tyre_age=ages, lapfrac=0.5, track_temp=T0, age_x_temp=0.0)))
    ax[1].plot(ages, final.predict(Xc), color=COL[c], lw=2, label=f"Ridge {c}"); ax[1].plot(ages, xg.predict(Xc), color=COL[c], lw=1.2, ls="--")
ax[1].set_xlabel("idade do pneu [voltas]"); ax[1].set_title("Efeito isolado da idade (modelos; — Ridge, -- XGBoost)", fontsize=10); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "01_degradacao_real.png"); plt.close(fig)

# ----------------------------------------------------------------- MAE por modelo
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ks = list(MODELS)
ax.barh(ks, [res["cv_mae_s"][k] for k in ks], color=[ps.GREY, ps.CYAN, ps.AMBER, ps.RED]); ax.invert_yaxis(); ax.set_xlabel("MAE em corrida inteira fora do treino [s]")
ax.set_title(f"Validação cruzada agrupada por corrida — {df.race.nunique()} corridas reais"); fig.tight_layout(); fig.savefig(OUT / "02_cv_real.png"); plt.close(fig)

# ----------------------------------------------------------------- estratégia numa corrida deixada de fora
test_race = [r for r in df.race.unique() if "Australian" in r or "Austral" in r][:1] or [df.race.unique()[0]]; test_race = test_race[0]
tr_mask = df.race.values != test_race; mdl = RidgePoly().fit(X[tr_mask], y[tr_mask])
N = int(n_total_laps[test_race]); Tt = float(df[df.race == test_race].track_temp.mean()); avail = [c for c in COL if (df[df.race == test_race].compound == c).sum() > 20]
def stint_time(c, n, start):
    ld = np.arange(start, start + n); age = np.arange(1, n + 1)
    return float(mdl.predict(feats(pd.DataFrame(dict(compound=c, tyre_age=age, lapfrac=ld / N, track_temp=Tt, age_x_temp=age * 0.0)))).sum())
strats = []
for stops in (1, 2):
    for comps in itertools.product(avail, repeat=stops + 1):
        if len(set(comps)) < 2: continue
        for cuts in itertools.combinations(range(8, N - 7), stops):
            ln = np.diff([0, *cuts, N])
            if (ln < 8).any(): continue
            if stops == 2 and (cuts[0] % 2 or cuts[1] % 2): continue
            t = sum(stint_time(c, int(n), int(s) + 1) for c, n, s in zip(comps, ln, np.cumsum([0, *ln[:-1]]))) + stops * loss
            strats.append((t, comps, tuple(int(x) for x in cuts)))
strats.sort(key=lambda s: s[0]); best = strats[0]
# estratégia realmente usada pelo vencedor (maior nº de voltas, melhor posição final)
rr = raw[raw.race == test_race]; fin = rr[rr.lap == rr.lap.max()].sort_values("pos" if "pos" in rr else "lap")
win = rr[rr.driver == (rr[rr.lap == N].sort_values("lap").driver.iloc[0] if (rr.lap == N).any() else rr.driver.iloc[0])]
win_comps = [c for c, _ in itertools.groupby(win.sort_values("lap").compound.tolist())]
res["estrategia"] = dict(corrida=test_race, voltas=N, prevista_otima=dict(compostos=list(best[1]), voltas_de_troca=list(best[2]), tempo_perdido_total_vs_ritmo_base_s=round(best[0], 1)),
                         top3=[dict(compostos=list(s[1]), trocas=list(s[2]), delta_s=round(s[0] - best[0], 3)) for s in strats[:3]],
                         usada_pelo_piloto_de_referencia=dict(piloto=str(win.driver.iloc[0]), compostos=win_comps))
print(json.dumps(res["estrategia"], ensure_ascii=False))
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, (t, comps, cuts) in enumerate(strats[:6][::-1]):
    ed = [0, *cuts, N]
    for c, a_, b_ in zip(comps, ed[:-1], ed[1:]): ax.barh(i, b_ - a_, left=a_, color=COL[c], edgecolor="#0b0f17")
    ax.text(N + 1, i, f"+{t - best[0]:.2f} s", va="center", fontsize=9)
ax.set_yticks(range(6), [f"#{6 - i}" for i in range(6)]); ax.set_xlabel("volta"); ax.set_title(f"{test_race}: melhores estratégias previstas (modelo treinado SEM esta corrida; perda de pit {loss:.1f} s)")
fig.tight_layout(); fig.savefig(OUT / "03_estrategias_real.png"); plt.close(fig)
(OUT / "resultados_real.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
