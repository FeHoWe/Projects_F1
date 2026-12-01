"""Política de aerodinâmica ativa (modo X / Z) e modelo de atraso do atuador."""
import numpy as np
from .lapsim import simulate_lap


def active_mode(track, radius_threshold, lookahead):
    """Modo Z (1.0) se houver curva mais fechada que `radius_threshold` [m] nos
    próximos `lookahead` [m]; senão modo X (0.0)."""
    kabs = np.abs(track.kappa)
    w = int(lookahead / track.ds) + 1
    idx = (np.arange(track.n)[:, None] + np.arange(w)[None, :]) % track.n
    kf = kabs[idx].max(axis=1)
    return (kf > 1.0 / radius_threshold).astype(float)


def apply_actuator_lag(dt, command, tau):
    """Primeira ordem no tempo: dλ/dt = (cmd − λ)/τ. Roda 2 voltas p/ regime."""
    if tau <= 0:
        return command.copy()
    n = len(command)
    lam = float(command[-1])
    out = np.empty(n)
    for _ in range(2):
        for i in range(n):
            lam += (command[i] - lam) * (1.0 - np.exp(-dt[i] / tau))
            out[i] = lam
    return out


def simulate_active(track, veh, command, tau=0.0, iters=3, **kw):
    """Simulação com atuador de aerodinâmica com atraso (iteração ponto fixo)."""
    lam = command.copy()
    for _ in range(iters if tau > 0 else 1):
        r = simulate_lap(track, veh, lam=lam, **kw)
        if tau <= 0:
            break
        lam = apply_actuator_lag(r["dt"], command, tau)
    r["lam"] = lam
    r["command"] = command
    return r
