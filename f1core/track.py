"""Pistas sintéticas fechadas (genéricas, não são réplicas de circuitos reais).

A geometria é uma curva polar fechada (superelipse modulada por harmônicos de
Fourier), o que garante circuito fechado e sem auto-interseção. Os parâmetros
(`seed`) foram escolhidos por busca automática para dar:
  - "fast":   5,3 km, ~40 % em reta, raio mínimo ~50 m, ~12 curvas (circuito de potência)
  - "twisty": 2,4 km, raio mínimo ~24 m, ~17 curvas (circuito travado/urbano)
A curvatura é suavizada (transições tipo clotoide) e reamostrada em passo ds.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass
class Track:
    name: str
    s: np.ndarray       # posição ao longo da pista [m]
    kappa: np.ndarray   # curvatura com sinal [1/m]
    x: np.ndarray
    y: np.ndarray
    ds: float

    @property
    def length(self):
        return float(self.s[-1] + self.ds)

    @property
    def n(self):
        return len(self.s)

    @property
    def radius(self):
        k = np.abs(self.kappa)
        return np.where(k > 1e-6, 1.0 / np.maximum(k, 1e-6), np.inf)


_PRESETS = {
    # a, b (semi-eixos), potência da superelipse, nº harmônicos, faixa de amplitude,
    # k máximo, comprimento alvo [m], seed, suavização [m]
    "fast": dict(name="Circuito Rápido (genérico)", a=1800, b=600, power=2.6, nh=7,
                 amp=(0.08, 0.22), kmax=12, length=5300.0, seed=1235, smooth=18.0),
    "twisty": dict(name="Circuito Travado (genérico)", a=800, b=450, power=2.0, nh=8,
                   amp=(0.08, 0.20), kmax=14, length=2400.0, seed=1048, smooth=6.0),
}


def _polar_curve(p, n=6000):
    rng = np.random.default_rng(p["seed"])
    harm = [(int(rng.integers(2, p["kmax"] + 1)), rng.uniform(*p["amp"]),
             rng.uniform(0, 2 * np.pi)) for _ in range(p["nh"])]
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    r = (np.abs(c / p["a"]) ** p["power"] + np.abs(s / p["b"]) ** p["power"]) ** (-1 / p["power"])
    for k, amp, ph in harm:
        r = r * (1 + amp * np.cos(k * phi + ph))
    return r * c, r * s


def _build(p, ds=5.0):
    x, y = _polar_curve(p)
    # reparametriza por comprimento de arco (curva fechada) e escala ao comprimento alvo
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    sc = p["length"] / seg.sum()
    x, y, seg = x * sc, y * sc, seg * sc
    sarc = np.r_[0.0, np.cumsum(seg)]
    n = int(round(p["length"] / ds))
    sg = np.arange(n) * (p["length"] / n)
    xg = np.interp(sg, sarc, np.r_[x, x[0]])
    yg = np.interp(sg, sarc, np.r_[y, y[0]])
    dsr = p["length"] / n
    # curvatura com sinal (derivadas periódicas) + suavização
    sig = 15.0 / dsr   # suavização da geometria: 15 m (independente de ds)
    xs, ys = gaussian_filter1d(xg, sig, mode="wrap"), gaussian_filter1d(yg, sig, mode="wrap")
    dx, dy = np.gradient(xs, dsr), np.gradient(ys, dsr)
    ddx, ddy = np.gradient(dx, dsr), np.gradient(dy, dsr)
    k = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
    k = gaussian_filter1d(k, max(p["smooth"] / dsr, 0.5), mode="wrap")
    return Track(p["name"], sg, k, xg, yg, dsr)


def make_track(kind="fast", ds=5.0):
    if kind not in _PRESETS:
        raise ValueError(f"pista desconhecida: {kind}")
    return _build(_PRESETS[kind], ds)


def track_from_xy(x, y, ds=5.0, name="pista real", smooth_m=12.0):
    """Constrói uma Track fechada a partir de coordenadas X/Y [m] de UMA volta (ex.: telemetria real).

    Passos: fecha o laço, ajusta spline periódica suavizada, reamostra a passo ds [m] e calcula a
    curvatura com sinal pela variação do ângulo de proa (suavizada em smooth_m metros).
    """
    from scipy.interpolate import splprep, splev
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.r_[True, np.hypot(np.diff(x), np.diff(y)) > 0.5]                  # remove amostras repetidas
    x, y = x[keep], y[keep]
    if np.hypot(x[-1] - x[0], y[-1] - y[0]) < 60: x, y = x[:-1], y[:-1]          # última amostra ~ largada: fecha o laço
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]])); L0 = seg.sum()
    tck, _ = splprep([np.r_[x, x[0]], np.r_[y, y[0]]], s=len(x) * 2.0 ** 2, per=True)      # ~2 m de ruído GPS
    u = np.linspace(0, 1, 20000, endpoint=False); xs, ys = splev(u, tck)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(np.r_[xs, xs[0]]), np.diff(np.r_[ys, ys[0]])))]; L = arc[-1]
    n = int(round(L / ds)); ds = L / n; s = np.arange(n) * ds
    xr, yr = np.interp(s, arc[:-1], xs), np.interp(s, arc[:-1], ys)
    sig = max(smooth_m / ds, 0.5)
    xs_, ys_ = gaussian_filter1d(xr, sig, mode="wrap"), gaussian_filter1d(yr, sig, mode="wrap")
    th = np.unwrap(np.arctan2(np.gradient(ys_), np.gradient(xs_)))
    kappa = np.gradient(th, ds); kappa = gaussian_filter1d(kappa, max(8.0 / ds, 0.5), mode="wrap")
    return Track(name=name, s=s, kappa=kappa, x=xs_, y=ys_, ds=ds)
