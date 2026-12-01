"""Estimação de movimento do veículo por visão computacional monocular (OpenCV).

Método (campo de fluxo óptico esparso + geometria de plano de solo):
  • Campo DISTANTE (colinas/horizonte, rows acima do horizonte): sem translação aparente ->
        fluxo horizontal  ->  taxa de guinada ψ̇        fluxo vertical -> taxa de arfagem θ̇
  • Campo de SOLO (abaixo do horizonte): após remover a rotação,
        d = v−y_h = f·h/Z  ->  d' = f·h/(Z − V·dt)  ->  V = [Δ/d / (1 + Δ/d)] · f·h / (d·dt)
    requer calibração (f, h) e solo plano. O horizonte y_h é corrigido pela arfagem integrada.
"""
from dataclasses import dataclass
import numpy as np, cv2


@dataclass
class Camera:
    f: float = 500.0      # distância focal [px]
    h: float = 0.9        # altura da câmera [m]
    cx: float = 320.0
    cy: float = 180.0


LK = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


FB_THR = 2.0   # px: tolerância do teste ida-e-volta do LK


def detect_horizon(g, prev, cam, win=40):
    """Linha do horizonte = maior degrau vertical do perfil médio por linha (borda solo/campo distante)."""
    prof = g.astype(np.float32).mean(axis=1)
    grad = np.abs(prof[2:] - prof[:-2]) / 2.0                       # gradiente vertical por linha
    lo, hi = int(max(prev - win, 3)), int(min(prev + win, len(prof) - 4))
    seg = grad[lo - 1:hi - 1]
    if len(seg) < 5 or seg.max() < 0.3: return prev, False
    i = int(np.argmax(seg)); r = lo + i
    if 1 <= i < len(seg) - 1:                                      # refinamento parabólico
        d = seg[i - 1] - 2 * seg[i] + seg[i + 1]
        if abs(d) > 1e-6: r = r + 0.5 * (seg[i - 1] - seg[i + 1]) / d
    return float(r), True


def analyze(frames, fps, cam: Camera, keep_vis=False):
    """frames: iterável de imagens BGR/gray. Devolve séries temporais das estimativas.

    Três variantes de velocidade (para mostrar o efeito da arfagem):
      speed        — horizonte DETECTADO em cada quadro (remove a arfagem sem deriva)
      speed_pitch  — horizonte a partir da arfagem integrada do fluxo distante (deriva)
      speed_naive  — horizonte fixo no centro (ignora a arfagem)
    """
    dt = 1.0 / fps
    prev = None; theta = 0.0; yh_det = cam.cy; yh_p = None
    keys = ("speed", "speed_pitch", "speed_naive", "yaw_rate", "pitch", "horizon", "n_far", "n_ground")
    out = {k: [] for k in keys}; out["vis"] = {}
    last = dict(speed=0.0, speed_pitch=0.0, speed_naive=0.0, yaw=0.0, dth=0.0)
    for k, fr in enumerate(frames):
        g = fr if fr.ndim == 2 else cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if prev is None:
            yh_det, _ = detect_horizon(g, yh_det, cam)
            prev = g; yh_p = yh_det
            for key in keys: out[key].append(0.0 if key != "horizon" else yh_det)
            continue
        yh_prev = yh_det
        yh_int = yh_p
        H, W = g.shape
        far_mask = np.zeros_like(g); gnd_mask = np.zeros_like(g)
        r0, r1 = int(max(yh_prev - 70, 0)), int(max(yh_prev - 3, 1))
        far_mask[r0:r1, :] = 255
        v_guess = max(last["speed"], 20.0)       # janela de solo adaptativa: fluxo por quadro rastreável (~10 px)
        span = int(np.clip(np.sqrt(10.0 * cam.f * cam.h / (v_guess * dt)), 45, 130))
        gnd_mask[int(min(yh_prev + 28, H - 1)):int(min(yh_prev + 28 + span, H)), :] = 255
        res = {}
        for name, mask in (("far", far_mask), ("gnd", gnd_mask)):
            ys, xs = np.nonzero(mask[::8, ::8]); p0 = np.stack([xs * 8, ys * 8], axis=1).astype(np.float32).reshape(-1, 1, 2)
            if len(p0) == 0: res[name] = (np.empty((0, 2)), np.empty((0, 2))); continue
            p1, st, err = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **LK)
            p0b, _, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **LK)           # verificação ida-e-volta
            ok = (st.ravel() == 1) & (np.linalg.norm(p0.reshape(-1, 2) - p0b.reshape(-1, 2), axis=1) < FB_THR)
            res[name] = (p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok])
        (a0, a1), (b0, b1) = res["far"], res["gnd"]
        if len(a0) >= 6:       # campo distante: só rotação
            last["yaw"] = -np.median(np.arctan((a1[:, 0] - cam.cx) / cam.f) - np.arctan((a0[:, 0] - cam.cx) / cam.f)) / dt
            last["dth"] = -np.median(a1[:, 1] - a0[:, 1]) / cam.f
            dy_far = np.median(a1[:, 1] - a0[:, 1]); v_far = np.median(a0[:, 1])
        else:
            last["dth"] = 0.0; dy_far = 0.0; v_far = yh_prev - 20
        yh_det, hok = detect_horizon(g, yh_prev + dy_far, cam, win=8)   # predição pelo fluxo distante + refino local (evita bordas falsas)
        theta += last["dth"]; yh_p = yh_p + dy_far          # horizonte integrado do fluxo distante (com deriva)
        sc = lambda row: 1 + ((row - cam.cy) / cam.f) ** 2           # fator de rotação (arfagem) por linha
        for tag, yh1, shift in (("speed", yh_prev, (yh_det - yh_prev) if hok else None),
                                ("speed_pitch", yh_int, dy_far), ("speed_naive", cam.cy, 0.0)):
            val = last[tag]
            if len(b0) >= 12 and shift is not None:
                row = b0[:, 1]; dy = b1[:, 1] - b0[:, 1]
                dy = dy - shift * sc(row) / sc(yh1)                  # remove o deslocamento rotacional
                den = (row - yh1) ** 2; good = den > 900
                if good.sum() >= 8:
                    d = np.sqrt(den[good]); rel = dy[good] / d           # inversão EXATA da projeção (não linearizada)
                    val = float(np.median(rel / (1 + rel) * cam.f * cam.h / (d * dt)))
            last[tag] = val
        for key, val in (("speed", last["speed"]), ("speed_pitch", last["speed_pitch"]), ("speed_naive", last["speed_naive"]),
                         ("yaw_rate", last["yaw"]), ("pitch", theta), ("horizon", yh_det), ("n_far", len(a0)), ("n_ground", len(b0))):
            out[key].append(val)
        if keep_vis and k in keep_vis:
            out["vis"][k] = (g.copy(), a0, a1, b0, b1, yh_det)
        prev = g
    for key in keys: out[key] = np.array(out[key])
    return out


def smooth(x, k=7):
    from scipy.ndimage import median_filter, uniform_filter1d
    return uniform_filter1d(median_filter(x, size=k, mode="nearest"), size=5, mode="nearest")


def read_video(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    return frames, fps
