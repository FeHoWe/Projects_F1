"""Projeto 6 — Visão computacional em vídeo onboard (OpenCV): movimento aparente do carro.

Rastreia pontos com fluxo óptico (Lucas-Kanade piramidal) e estima, por geometria de plano de solo:
  • taxa de guinada  (fluxo horizontal do campo distante)
  • linha do horizonte / arfagem (borda solo-horizonte detectada por quadro)
  • velocidade (fluxo vertical do solo, com a arfagem removida)
Como a verdade de campo do vídeo sintético é conhecida, MEDIMOS o erro e documentamos as limitações.
Para usar um vídeo real: python analyze_video.py meu_video.mp4 --f 900 --h 0.9
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synth_video import render, ground_truth, F_PX, CAM_H, CX, CY, FPS
from vision import Camera, analyze, smooth, read_video
from f1core import plotstyle as ps
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "outputs"; OUT.mkdir(exist_ok=True)
VIDEO = OUT / "onboard_sintetico.mp4"
if not VIDEO.exists():
    t0 = time.time(); render(VIDEO); print(f"vídeo sintético gerado em {time.time() - t0:.0f} s")
t, v, a, yaw_rate, pitch = ground_truth()
frames, fps = read_video(VIDEO)
cam = Camera(f=F_PX, h=CAM_H, cx=CX, cy=CY)
KEEP = (45, 110, 200)
o = analyze(frames, fps, cam, keep_vis=KEEP)
n = min(len(t), len(o["speed"])); K0 = 20           # ignora os 0,7 s iniciais (inicialização)
yh_true = CY - F_PX * np.tan(pitch)
rm = lambda x, y: float(np.sqrt(np.mean((x[K0:n] - y[K0:n]) ** 2)))
mape = lambda x, y: float(100 * np.mean(np.abs(x[K0:n] - y[K0:n]) / y[K0:n]))
sp = {k: smooth(o[k]) for k in ("speed", "speed_pitch", "speed_naive")}
res = {"video": dict(resolucao="640x360", fps=int(fps), quadros=len(frames), duracao_s=round(len(frames) / fps, 1))}
res["velocidade"] = {k: dict(RMSE_ms=round(rm(sp[k], v), 2), MAPE_pct=round(mape(sp[k], v), 1), vies_ms=round(float(np.mean(sp[k][K0:n] - v[K0:n])), 2)) for k in sp}
res["guinada"] = dict(RMSE_rad_s=round(rm(smooth(o["yaw_rate"]), yaw_rate), 4), pico_verdadeiro=round(float(yaw_rate.max()), 3), pico_estimado=round(float(smooth(o["yaw_rate"]).max()), 3))
res["horizonte_RMSE_px"] = round(rm(o["horizon"], yh_true), 2)
from scipy.signal import savgol_filter
dt_ = 1 / fps; dec_t = savgol_filter(v, 31, 2, deriv=1, delta=dt_); dec_e = savgol_filter(sp["speed"], 31, 2, deriv=1, delta=dt_)
res["frenagem"] = dict(pico_decel_verdadeiro_ms2=round(float(dec_t.min()), 1), pico_decel_estimado_ms2=round(float(dec_e[K0:].min()), 1))
res["rastreamento"] = dict(pontos_solo_medios=round(float(o["n_ground"][1:].mean()), 1), pontos_solo_minimos=int(o["n_ground"][1:].min()),
                           pontos_distantes_medios=round(float(o["n_far"][1:].mean()), 1))

# ------------------------------------------------ Fig 1: estimativas vs verdade
fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
tt = t[:n]
ax[0].plot(tt, v[:n], color="white", lw=2.6, label="verdade")
ax[0].plot(tt, sp["speed"][:n], color=ps.RED, lw=1.8, label=f"horizonte detectado (RMSE {res['velocidade']['speed']['RMSE_ms']:.1f} m/s)")
ax[0].plot(tt, sp["speed_naive"][:n], color=ps.AMBER, lw=1.2, label=f"ignorando arfagem (RMSE {res['velocidade']['speed_naive']['RMSE_ms']:.1f} m/s)")
ax[0].plot(tt, sp["speed_pitch"][:n], color=ps.GREY, lw=1.0, label=f"horizonte integrado do fluxo, com deriva (RMSE {res['velocidade']['speed_pitch']['RMSE_ms']:.1f} m/s)")
ax[0].set_ylabel("m/s"); ax[0].set_ylim(0, 90); ax[0].legend(fontsize=8, loc="lower right"); ax[0].set_title("Velocidade")
ax[1].plot(tt, yaw_rate[:n], color="white", lw=2.6, label="verdade"); ax[1].plot(tt, smooth(o["yaw_rate"])[:n], color=ps.CYAN, lw=1.6, label="estimada")
ax[1].set_ylabel("rad/s"); ax[1].legend(fontsize=8); ax[1].set_title(f"Taxa de guinada (RMSE {res['guinada']['RMSE_rad_s']:.4f} rad/s)")
ax[2].plot(tt, yh_true[:n], color="white", lw=2.6, label="verdade"); ax[2].plot(tt, o["horizon"][:n], color=ps.GREEN, lw=1.5, label="detectado")
ax[2].set_ylabel("linha do horizonte [px]"); ax[2].invert_yaxis(); ax[2].legend(fontsize=8); ax[2].set_title(f"Horizonte / arfagem na frenagem (RMSE {res['horizonte_RMSE_px']:.1f} px)")
ax[3].plot(tt, o["n_ground"][:n], color=ps.AMBER, label="pontos de solo"); ax[3].plot(tt, o["n_far"][:n], color=ps.CYAN, label="pontos distantes")
ax[3].set_ylabel("nº de pontos rastreados"); ax[3].set_xlabel("tempo [s]"); ax[3].legend(fontsize=8); ax[3].set_title("Qualidade do rastreamento")
fig.tight_layout(); fig.savefig(OUT / "01_estimativas.png"); plt.close(fig)

# ------------------------------------------------ Fig 2: quadros com fluxo
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
titles = {45: "cruzeiro", 110: "frenagem forte", 200: "curva"}
for ax, k in zip(axs, KEEP):
    g, a0, a1, b0, b1, yh = o["vis"][k]
    ax.imshow(g, cmap="gray", vmin=0, vmax=255); ax.axhline(yh, color=ps.GREEN, lw=1)
    for p, q, c in ((a0, a1, ps.CYAN), (b0, b1, ps.AMBER)):
        for (x0, y0), (x1, y1) in list(zip(p, q))[::2]:
            ax.plot([x0, x0 + 3 * (x1 - x0)], [y0, y0 + 3 * (y1 - y0)], color=c, lw=1)
    ax.set_title(f"{titles[k]} — t = {t[k]:.1f} s  (fluxo ×3)", fontsize=10); ax.axis("off")
fig.tight_layout(); fig.savefig(OUT / "02_quadros_fluxo.png"); plt.close(fig)

# ------------------------------------------------ Fig 3: limitações (sensibilidade)
def speed_err(frames_, cam_):
    oo = analyze(frames_, fps, cam_); s = smooth(oo["speed"])
    return mape(s, v), float(np.mean(s[K0:n] - v[K0:n]))
lim = {}
hs = [0.8, 0.9, 1.0, 1.1, 1.2]
lim["altura_camera"] = [speed_err(frames, Camera(f=F_PX, h=CAM_H * s_, cx=CX, cy=CY))[0] for s_ in hs]
fs = [0.9, 0.95, 1.0, 1.05, 1.1]
lim["focal"] = [speed_err(frames, Camera(f=F_PX * s_, h=CAM_H, cx=CX, cy=CY))[0] for s_ in fs]
rng = np.random.default_rng(1)
noises = [0, 6, 12, 24]
lim["ruido"] = [speed_err([np.clip(f.astype(np.float32) + rng.normal(0, s_, f.shape), 0, 255).astype(np.uint8) for f in frames], cam)[0] for s_ in noises]
blurs = [0, 1.0, 2.0, 3.0]
lim["borrao"] = [speed_err([cv2.GaussianBlur(f, (0, 0), s_) if s_ else f for f in frames], cam)[0] for s_ in blurs]
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for a_, x, key, xl in ((ax[0], np.array(hs) * 100 - 100, "altura_camera", "erro na altura da câmera [%]"), (ax[1], np.array(fs) * 100 - 100, "focal", "erro na distância focal [%]"),
                       (ax[2], noises, "ruido", "ruído gaussiano [σ, níveis de cinza]"), (ax[3], blurs, "borrao", "desfoque [σ, px]")):
    a_.plot(x, lim[key], "o-", color=ps.RED); a_.set_xlabel(xl, fontsize=9)
ax[0].set_ylabel("erro médio da velocidade (MAPE) [%]"); fig.suptitle("Limitações: sensibilidade do erro de velocidade", color=ps.FG, y=1.02)
fig.tight_layout(); fig.savefig(OUT / "03_limitacoes.png", bbox_inches="tight"); plt.close(fig)
res["limitacoes_MAPE_pct"] = {"altura_camera_pct": dict(zip([int(s * 100 - 100) for s in hs], [round(x, 1) for x in lim["altura_camera"]])),
                              "focal_pct": dict(zip([int(round(s * 100 - 100)) for s in fs], [round(x, 1) for x in lim["focal"]])),
                              "ruido_sigma": dict(zip(noises, [round(x, 1) for x in lim["ruido"]])), "desfoque_sigma": dict(zip(blurs, [round(x, 1) for x in lim["borrao"]]))}
(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
