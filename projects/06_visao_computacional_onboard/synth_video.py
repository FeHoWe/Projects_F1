"""Gera um vídeo 'onboard' sintético (câmera na altura do santo-antônio) com verdade de campo.

Cena: plano de solo texturizado (ondas planas com anti-aliasing por distância) + horizonte com
colinas/postes (campo distante). A câmera percorre uma frenagem forte (caturra o nariz),
uma curva e uma saída em aceleração. Serve para MEDIR a precisão e as limitações do
método de visão, porque a velocidade, a guinada e o arfagem verdadeiros são conhecidos.
"""
import numpy as np, cv2

W, H, FPS = 640, 360, 30
F_PX = 500.0                 # distância focal [px]
CAM_H = 0.9                  # altura da câmera [m]
CX, CY = W / 2, H / 2


def ground_truth(duration=14.0):
    t = np.arange(0, duration, 1.0 / FPS)
    v = np.empty_like(t); a = np.zeros_like(t)
    v0, v_cr, v_min, v_end = 62.0, 62.0, 30.0, 52.0
    for i, ti in enumerate(t):
        if ti < 2.5: v[i] = v_cr
        elif ti < 5.0: v[i] = v_cr + (v_min - v_cr) * (0.5 - 0.5 * np.cos(np.pi * (ti - 2.5) / 2.5))   # frenagem suave
        elif ti < 6.5: v[i] = v_min
        else: v[i] = v_min + (v_end - v_min) * (1 - np.exp(-(ti - 6.5) / 3.0))
    a = np.gradient(v, t)
    yaw_rate = np.where((t > 5.0) & (t < 9.5), 0.42 * np.sin(np.pi * (t - 5.0) / 4.5) ** 2, 0.0)   # curva à direita
    pitch = -0.0009 * a                                    # nariz p/ baixo (+) na frenagem (a < 0)
    return t, v, a, yaw_rate, pitch


def _waves(rng, n=12):
    ang = rng.uniform(0, 2 * np.pi, n); lam = np.exp(rng.uniform(np.log(0.35), np.log(9.0), n))
    ph = rng.uniform(0, 2 * np.pi, n); amp = lam ** 0.25; amp /= amp.sum() * 0.35
    return ang, lam, ph, amp


def render(path, seed=0, noise_sigma=2.0, pitch_jitter=0.0004, duration=14.0, frame_range=None):
    rng = np.random.default_rng(seed)
    t, v, a, yaw_rate, pitch = ground_truth(duration)
    n = len(t); dt = 1.0 / FPS
    jit_p = rng.normal(0, pitch_jitter, n); pitch_cam = pitch + jit_p
    psi = np.cumsum(yaw_rate) * dt
    cam_x = np.cumsum(v * np.sin(psi)) * dt; cam_z = np.cumsum(v * np.cos(psi)) * dt
    ang, lam, ph, amp = _waves(rng)
    kx, kz = np.cos(ang) * 2 * np.pi / lam, np.sin(ang) * 2 * np.pi / lam
    hill_m = rng.integers(3, 9, 5); hill_p = rng.uniform(0, 2 * np.pi, 5); hill_a = rng.uniform(0.002, 0.007, 5)
    tex_m = rng.integers(25, 90, 6); tex_p = rng.uniform(0, 2 * np.pi, 6)
    post_b = rng.uniform(-np.pi, np.pi, 70)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    dcx = ((uu - CX) / F_PX).astype(np.float32); dcy = ((vv - CY) / F_PX).astype(np.float32)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for k in (range(n) if frame_range is None else range(*frame_range)):
        th, ps = pitch_cam[k], psi[k]
        y1 = dcy * np.cos(th) + np.sin(th); z1 = -dcy * np.sin(th) + np.cos(th)
        Xp = dcx * np.cos(ps) + z1 * np.sin(ps); Zp = -dcx * np.sin(ps) + z1 * np.cos(ps)
        ground = y1 > 1e-4
        tt = np.where(ground, CAM_H / np.maximum(y1, 1e-4), 1e4).astype(np.float32)
        Xg, Zg = cam_x[k] + tt * Xp, cam_z[k] + tt * Zp
        fp = tt ** 2 / (F_PX * CAM_H)                       # tamanho do pixel no solo (profundidade)
        tex = np.zeros_like(tt)
        for i in range(len(lam)):
            att = np.clip(lam[i] / (2 * np.maximum(fp, 1e-3)) - 0.5, 0, 1)
            tex += amp[i] * att * np.cos(kx[i] * Xg + kz[i] * Zg + ph[i])
        # manchas (marcas de pneu, tinta, brita): uma por célula com probabilidade, posição/raio por hash
        cs = 2.5
        ix, iz = np.floor(Xg / cs), np.floor(Zg / cs)
        def hsh(a, b, c): return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453))[0]
        r1, r2, r3, r4 = hsh(ix, iz, 1.0), hsh(ix, iz, 2.0), hsh(ix, iz, 3.0), hsh(ix, iz, 4.0)
        dxp, dzp = Xg - (ix + 0.2 + 0.6 * r2) * cs, Zg - (iz + 0.2 + 0.6 * r3) * cs
        rad = 0.25 + 0.45 * r4
        blob = np.exp(-(dxp ** 2 + dzp ** 2) / (2 * (0.5 * rad) ** 2)) * (r1 < 0.45) * np.sign(r4 - 0.5)
        blob *= np.clip(rad / (2 * np.maximum(fp, 1e-3)) - 0.25, 0, 1)
        g = 0.42 + 0.34 * np.tanh(1.3 * tex) + 0.30 * blob
        fog = np.exp(-np.minimum(tt, 3000) / 600.0)
        sky = 0.72 - 0.25 * (vv / H)
        gray = np.where(ground, g * fog + 0.70 * (1 - fog), sky)
        # campo distante (colinas + postes) por azimute e elevação reais do raio
        horiz = np.sqrt(Xp ** 2 + Zp ** 2)
        elev = np.arctan2(-y1, horiz); az = np.arctan2(Xp, Zp)    # azimute no mundo (Xp, Zp já incluem a guinada)
        hill_h = 0.040 + sum(hill_a[i] * np.sin(hill_m[i] * az + hill_p[i]) for i in range(5))
        far = 0.32 + 0.16 * sum(np.sin(tex_m[i] * az + tex_p[i]) for i in range(6)) / 3
        posts = sum(np.exp(-((az - b + np.pi) % (2 * np.pi) - np.pi) ** 2 / (2 * 0.0025 ** 2)) for b in post_b)
        hill = (~ground) & (elev <= hill_h)
        gray = np.where(hill, np.clip(far - 0.22 * np.clip(posts, 0, 1), 0.05, 1), gray)
        img = np.clip(gray * 255 + rng.normal(0, noise_sigma, gray.shape), 0, 255).astype(np.uint8)
        vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    vw.release()
    return dict(t=t, v=v, a=a, yaw_rate=yaw_rate, pitch=pitch_cam, psi=psi)
