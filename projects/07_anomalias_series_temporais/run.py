"""Projeto 7 — Detecção de anomalias em séries temporais: autoencoder LSTM vs métodos simples."""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bearing_data import make_run, features, FEATURE_NAMES
from f1core import plotstyle as ps
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
ONSET, W, TRAIN_END = 400, 12, 280          # janela de 12 snapshots; treino [0,280), validação [280,400)
SEEDS = list(range(8))


class LSTMAE(nn.Module):
    def __init__(s, d, h=16, z=6):
        super().__init__(); s.enc = nn.LSTM(d, h, batch_first=True); s.to_z = nn.Linear(h, z)
        s.from_z = nn.Linear(z, h); s.dec = nn.LSTM(h, h, batch_first=True); s.out = nn.Linear(h, d)
    def forward(s, x):
        _, (h, _) = s.enc(x); z = s.to_z(h[-1])
        d, _ = s.dec(s.from_z(z).unsqueeze(1).repeat(1, x.shape[1], 1)); return s.out(d)


def windows(F):
    return np.stack([F[i:i + W] for i in range(len(F) - W + 1)])        # janela i termina em i+W-1


def lstm_scores(F, seed):
    mu, sd = F[:TRAIN_END].mean(0), F[:TRAIN_END].std(0) + 1e-9
    Z = ((F - mu) / sd).astype(np.float32); Wn = torch.tensor(windows(Z))
    tr = Wn[: TRAIN_END - W + 1]; torch.manual_seed(seed)
    m = LSTMAE(Z.shape[1]); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for ep in range(120):
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 32):
            b = tr[perm[i:i + 32]]; loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): e = ((m(Wn) - Wn) ** 2).mean((1, 2)).numpy()
    return np.concatenate([np.full(W - 1, np.nan), e])                  # alinhado ao snapshot final da janela


def zscore_scores(F):                      # baseline simples: |z| máximo das features, vs. saudável de treino
    mu, sd = F[:TRAIN_END].mean(0), F[:TRAIN_END].std(0) + 1e-9
    return np.abs((F - mu) / sd).max(1)


def rms_only_scores(F):                    # baseline mais simples ainda: só o RMS
    mu, sd = F[:TRAIN_END, 0].mean(), F[:TRAIN_END, 0].std() + 1e-9
    return np.abs((F[:, 0] - mu) / sd)


def iforest_scores(F, seed):
    mu, sd = F[:TRAIN_END].mean(0), F[:TRAIN_END].std(0) + 1e-9
    m = IsolationForest(n_estimators=200, random_state=seed).fit((F[:TRAIN_END] - mu) / sd)
    return -m.score_samples((F - mu) / sd)


def evaluate(score, y):
    """Limiar = percentil 99 dos escores na validação saudável; alarme exige 3 consecutivos acima."""
    val = score[TRAIN_END:ONSET]; thr = np.nanpercentile(val, 99)
    raw = (score > thr).astype(int); raw[np.isnan(score)] = 0
    alarm = np.array([raw[max(0, i - 2): i + 1].sum() == 3 for i in range(len(raw))]).astype(int)
    idx = np.arange(len(y)); ev = idx >= TRAIN_END                        # avalia validação saudável + teste
    yt, st, at = y[ev], score[ev], alarm[ev]
    auc = roc_auc_score(yt, np.nan_to_num(st))
    hit = np.where(alarm[ONSET:] == 1)[0]
    delay = int(hit[0]) if len(hit) else np.nan
    fa = float(alarm[TRAIN_END:ONSET].mean())
    return dict(auc=auc, precision=precision_score(yt, at, zero_division=0), recall=recall_score(yt, at), f1=f1_score(yt, at),
                delay=delay, false_alarm=fa, thr=thr)


t0 = time.time(); allres = {k: [] for k in ("LSTM-AE", "IsolationForest", "z-score (8 feat.)", "z-score (só RMS)")}; example = None
for sd_ in SEEDS:
    X, y, sev = make_run(sd_); F = features(X)
    sc = {"LSTM-AE": lstm_scores(F, sd_), "IsolationForest": iforest_scores(F, sd_), "z-score (8 feat.)": zscore_scores(F), "z-score (só RMS)": rms_only_scores(F)}
    for k, s in sc.items(): allres[k].append(evaluate(s, y))
    if sd_ == 0: example = (X, F, sev, sc)
    print(f"seed {sd_} ok ({time.time() - t0:.0f}s)", flush=True)

summary = {}
for k, L in allres.items():
    d = [r["delay"] for r in L]; found = [x for x in d if not np.isnan(x)]
    summary[k] = dict(AUC=round(float(np.mean([r["auc"] for r in L])), 3), precisao=round(float(np.mean([r["precision"] for r in L])), 3),
                      recall=round(float(np.mean([r["recall"] for r in L])), 3), F1=round(float(np.mean([r["f1"] for r in L])), 3),
                      atraso_medio_snapshots=round(float(np.mean(found)), 1) if found else None, detectou_em=f"{len(found)}/{len(L)}",
                      alarmes_falsos_pct=round(100 * float(np.mean([r["false_alarm"] for r in L])), 2))
# severidade mínima detectada (a severidade cresce 0,012/snapshot; ruído ~0,35)
sevmin = {k: round(float(np.nanmean([0.012 * r["delay"] if not np.isnan(r["delay"]) else np.nan for r in L])), 3) for k, L in allres.items()}
res = dict(config=dict(fs_hz=12000, snapshot_s=0.25, snapshots=600, inicio_falha=ONSET, janela=W, treino_ate=TRAIN_END, sementes=len(SEEDS)), metricas=summary, severidade_media_no_alarme=sevmin)
(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False)); print(json.dumps(res, indent=1, ensure_ascii=False))

# ---- figuras
X, F, sev, sc = example; C = {"LSTM-AE": ps.RED, "IsolationForest": ps.CYAN, "z-score (8 feat.)": ps.AMBER, "z-score (só RMS)": ps.GREY}
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=False)
ax[0].plot(np.arange(len(X[0])) / 12000, X[100], color=ps.GREEN, lw=0.7, label="saudável (snapshot 100)")
ax[0].plot(np.arange(len(X[0])) / 12000, X[560] - 6, color=ps.RED, lw=0.7, label="falha avançada (snapshot 560), deslocado")
ax[0].set_xlabel("tempo [s]"); ax[0].set_ylabel("aceleração [u.a.]"); ax[0].legend(fontsize=8); ax[0].set_title("Vibração sintética: impulsos periódicos aparecem com a falha")
for j, nme in enumerate(FEATURE_NAMES):
    z = (F[:, j] - F[:TRAIN_END, j].mean()) / (F[:TRAIN_END, j].std() + 1e-9); ax[1].plot(z, lw=0.9, label=nme)
ax[1].axvline(ONSET, color="white", ls="--"); ax[1].set_ylim(-5, 40); ax[1].set_xlabel("snapshot"); ax[1].set_ylabel("feature (z)"); ax[1].legend(fontsize=7, ncol=4)
ax[1].set_title("Features normalizadas pelo trecho saudável de treino"); fig.tight_layout(); fig.savefig(OUT / "01_dados_features.png"); plt.close(fig)

fig, ax = plt.subplots(len(sc), 1, figsize=(11, 8), sharex=True)
for a_, (k, s) in zip(ax, sc.items()):
    a_.semilogy(np.maximum(s, 1e-6), color=C[k], lw=1.1); thr = np.nanpercentile(s[TRAIN_END:ONSET], 99)
    a_.axhline(thr, color="white", ls=":", lw=1); a_.axvline(ONSET, color="white", ls="--", lw=1); a_.axvspan(TRAIN_END, ONSET, color="white", alpha=0.06)
    a_.set_ylabel("escore"); a_.set_title(f"{k} — AUC {summary[k]['AUC']:.3f}, atraso médio {summary[k]['atraso_medio_snapshots']} snapshots", fontsize=10)
ax[-1].set_xlabel("snapshot  (tracejado: início da falha; faixa clara: validação p/ limiar)"); fig.tight_layout(); fig.savefig(OUT / "02_escores.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); ks = list(summary)
for a_, (met, ttl) in zip(ax, (("AUC", "AUC (maior = melhor)"), ("atraso_medio_snapshots", "atraso até o alarme [snapshots] (menor = melhor)"), ("alarmes_falsos_pct", "alarmes falsos na validação [%]"))):
    vals = [summary[k][met] if summary[k][met] is not None else 0 for k in ks]
    a_.barh(ks, vals, color=[C[k] for k in ks]); a_.set_title(ttl, fontsize=9); a_.invert_yaxis()
for a_ in ax[1:]: a_.set_yticklabels([])
fig.tight_layout(); fig.savefig(OUT / "03_comparacao.png"); plt.close(fig)
