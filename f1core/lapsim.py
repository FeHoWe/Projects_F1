"""Simulador de tempo de volta quasi-estático (massa pontual) com aerodinâmica.

Algoritmo clássico de 3 passes:
  1) velocidade máxima em curva a cada ponto (equilíbrio lateral, com downforce);
  2) passe adiante: aceleração limitada por potência e tração (elipse de atrito);
  3) passe para trás: frenagem limitada por aderência + arrasto.

Hipóteses (documentadas no README de cada projeto): massa pontual, μ constante,
sem transferência de carga, sem inclinação de pista, atuação aero instantânea.
"""
from dataclasses import dataclass, field
import numpy as np
from .aero import WingModel, RHO

G = 9.81


@dataclass
class Vehicle:
    mass: float = 800.0          # kg (carro + piloto + combustível médio)
    power: float = 600e3         # W de potência de tração (ICE) nas rodas
    mu: float = 2.0              # atrito pneu-pista (pico) na carga estática m·g
    load_sens: float = 0.25      # sensibilidade do pneu à carga: μ ∝ (N/mg)^(-load_sens)
    rear_load: float = 0.55      # fração da carga normal no eixo traseiro (tração)
    crr: float = 0.012           # resistência ao rolamento
    v_max: float = 100.0         # m/s (limite de relação de marcha ~360 km/h)
    brake_g_max: float = 6.0     # limite de frenagem do sistema (g)
    wing: WingModel = field(default_factory=WingModel)


def _as_arr(x, n):
    x = np.asarray(x, dtype=float)
    return np.full(n, float(x)) if x.ndim == 0 else x


def max_tire_force(veh: Vehicle, N):
    """Força de atrito máxima (todos os pneus) para carga normal total N."""
    N0 = veh.mass * G
    return veh.mu * N0 * (np.asarray(N) / N0) ** (1.0 - veh.load_sens)


def corner_speed_limit(veh: Vehicle, kappa_abs, cla):
    """Resolve m v² κ = F_max(N(v)), N = m g + ½ ρ ClA v², por bisseção (vetorizado)."""
    kappa_abs, cla = np.broadcast_arrays(np.asarray(kappa_abs, float), np.asarray(cla, float))
    lo, hi = np.full(kappa_abs.shape, 1.0), np.full(kappa_abs.shape, float(veh.v_max))
    f = lambda v: max_tire_force(veh, veh.mass * G + 0.5 * RHO * cla * v * v) - veh.mass * v * v * kappa_abs
    ok_at_max = f(hi) >= 0                         # em reta/curva suave: limitado por v_max
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        pos = f(mid) >= 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return np.where(ok_at_max, float(veh.v_max), lo)


def simulate_lap(track, veh: Vehicle, lam=None, cla=None, cda=None, p_extra=None):
    """Simula uma volta.

    lam   : nível aero (escalar ou vetor por ponto) -> usa veh.wing; OU
    cla/cda: coeficientes diretos (escalar ou vetor).
    p_extra: callable(v, i) -> potência elétrica extra de tração (W) [ERS].
    """
    n, ds = track.n, track.ds
    if cla is None:
        lam = _as_arr(1.0 if lam is None else lam, n)
        cla, cda = veh.wing.coefficients(lam)
    cla, cda = _as_arr(cla, n), _as_arr(cda, n)
    kabs = np.abs(track.kappa)
    m = veh.mass

    vlim = corner_speed_limit(veh, kabs, cla)
    i0 = int(np.argmin(vlim))                      # começa no ponto mais lento
    roll = lambda a: np.roll(a, -i0)
    unroll = lambda a: np.roll(a, i0)
    kr, clar, cdar, vlr = roll(kabs), roll(cla), roll(cda), roll(vlim)

    def forces(v, k, cl, cd):
        N = m * G + 0.5 * RHO * cl * v * v
        f_lim = np.sqrt(max(0.0, float(max_tire_force(veh, N)) ** 2 - (m * v * v * k) ** 2))
        drag = 0.5 * RHO * cd * v * v + veh.crr * N
        return f_lim, drag

    v = vlr.copy()
    # passe adiante (aceleração)
    for i in range(n - 1):
        f_lim, drag = forces(v[i], kr[i], clar[i], cdar[i])
        pw = veh.power + (p_extra(v[i], (i + i0) % n) if p_extra else 0.0)
        f_drive = min(pw / max(v[i], 1.0), veh.rear_load * f_lim)
        a = (f_drive - drag) / m
        v_next = np.sqrt(max(v[i] ** 2 + 2 * a * ds, 0.0))
        v[i + 1] = min(vlr[i + 1], v_next)
    # passe para trás (frenagem); fecha no ponto 0 (mínimo global)
    for i in range(n - 1, 0, -1):
        v_next = v[i + 1] if i + 1 < n else v[0]
        f_lim, drag = forces(v_next, kr[i], clar[i], cdar[i])
        f_brake = min(f_lim, veh.brake_g_max * m * G)
        d = (f_brake + drag) / m
        v_prev = np.sqrt(v_next ** 2 + 2 * d * ds)
        v[i] = min(v[i], v_prev)

    v = unroll(v)
    v_next = np.roll(v, -1)
    a_long = (v_next ** 2 - v ** 2) / (2 * ds)
    v_mid = 0.5 * (v + v_next)
    dt = ds / np.maximum(v_mid, 1.0)
    t = np.concatenate([[0.0], np.cumsum(dt)[:-1]])

    N = m * G + 0.5 * RHO * cla * v ** 2
    drag = 0.5 * RHO * cda * v ** 2 + veh.crr * N
    f_wheel = m * a_long + drag              # >0 tração, <0 frenagem
    return dict(
        lap_time=float(dt.sum()), s=track.s, v=v, t=t, dt=dt, a_long=a_long,
        a_lat=v ** 2 * track.kappa, f_wheel=f_wheel, p_wheel=f_wheel * v,
        drag=drag, cla=cla, cda=cda, vlim=vlim,
    )
