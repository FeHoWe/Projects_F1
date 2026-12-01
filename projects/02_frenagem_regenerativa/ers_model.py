"""Modelo simplificado de recuperação/implantação de energia (MGU-K + bateria).

Valores-padrão INSPIRADOS nos regulamentos recentes (MGU-K 350 kW, bateria de
~4 MJ utilizáveis, limite de recuperação ~8,5 MJ/volta, redução da implantação
acima de ~290 km/h). Tudo é parametrizável — são números de ordem de grandeza
para fins didáticos, não os dados de uma equipe.
"""
from dataclasses import dataclass
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from f1core import simulate_lap

MJ = 1e6


@dataclass
class ErsParams:
    k_max: float = 350e3          # W, potência mecânica máx. do MGU-K
    eff_k: float = 0.96           # eficiência motor/gerador + inversor
    eff_in: float = 0.97          # eficiência de carga da bateria
    eff_out: float = 0.97         # eficiência de descarga da bateria
    cap_mj: float = 4.0           # janela utilizável de energia [MJ]
    recov_cap_mj: float = 8.5     # limite de recuperação por volta [MJ]
    taper_start: float = 290 / 3.6  # m/s: começa a reduzir a implantação
    taper_end: float = 345 / 3.6    # m/s: implantação zero

    def taper(self, v):
        return np.clip((self.taper_end - v) / (self.taper_end - self.taper_start), 0.0, 1.0)


def run(track, veh, ers: ErsParams, u, lam=0.5):
    """Simula uma volta com alocação de implantação u[i] ∈ [0,1] (fração da potência
    disponível) e devolve resultado + contabilidade de energia/SoC."""
    u = np.asarray(u, float)
    n = track.n
    p_extra = lambda v, i: u[i] * ers.k_max * float(ers.taper(v))
    r = simulate_lap(track, veh, lam=lam, p_extra=p_extra)
    return account(track, veh, ers, r)


def account(track, veh, ers, r):
    dt, v, pw = r["dt"], r["v"], r["p_wheel"]
    # ---- recuperação: potência de frenagem nas rodas, limitada ao MGU-K
    p_brake = np.maximum(-pw, 0.0)
    p_reg = np.minimum(p_brake, ers.k_max)
    e_reg_elec = np.sum(p_reg * dt) * ers.eff_k * ers.eff_in      # J na bateria (antes do limite)
    scale = min(1.0, ers.recov_cap_mj * MJ / max(np.sum(p_reg * dt) * ers.eff_k, 1.0))
    p_reg = p_reg * scale
    p_chg = p_reg * ers.eff_k * ers.eff_in                       # W entrando na bateria
    # ---- implantação realmente usada: acima da potência do motor a combustão
    p_ers = np.clip(pw - veh.power, 0.0, ers.k_max * ers.taper(v))
    p_dis = p_ers / (ers.eff_k * ers.eff_out)                    # W saindo da bateria
    soc, soc_start, waste, short = _soc_dynamics(ers, p_chg * dt, p_dis * dt)
    out = dict(r)
    out.update(p_reg=p_reg, p_ers=p_ers, p_chg=p_chg, p_dis=p_dis, soc=soc,
               e_in=float(np.sum(p_chg * dt) - waste), e_out=float(np.sum(p_dis * dt) - short),
               e_waste=float(waste), e_short=float(short),
               soc_swing=float(soc.max() - soc.min()), soc_periodic_err=float(soc[-1] - soc_start),
               recovery_cap_binding=bool(scale < 1.0))
    return out


def _soc_dynamics(ers, e_chg, e_dis, laps=3):
    """Dinâmica da bateria com saturação [0, cap], por `laps` voltas seguidas.
    Devolve a trajetória da última volta (em J), SoC inicial dela e as perdas dessa volta:
    energia de recuperação desperdiçada (bateria cheia) e implantação não atendida (vazia)."""
    cap = ers.cap_mj * MJ
    soc = 0.5 * cap
    for lap in range(laps):
        start, waste, short = soc, 0.0, 0.0
        trace = np.empty(len(e_chg))
        for i in range(len(e_chg)):
            soc += e_chg[i] - e_dis[i]
            if soc > cap: waste += soc - cap; soc = cap
            elif soc < 0.0: short += -soc; soc = 0.0
            trace[i] = soc
    return trace, start, waste, short


def sensitivity(track, veh, ers, base_u, block_m=50.0, lam=0.5):
    """Valor marginal da implantação por bloco: segundos poupados por MJ gasto."""
    block = max(int(block_m / track.ds), 1)
    nb = int(np.ceil(track.n / block))
    base = run(track, veh, ers, base_u, lam)
    gains, costs = np.zeros(nb), np.zeros(nb)
    for b in range(nb):
        u = base_u.copy()
        u[b * block:(b + 1) * block] = 1.0
        rr = run(track, veh, ers, u, lam)
        gains[b] = base["lap_time"] - rr["lap_time"]
        costs[b] = rr["e_out"] - base["e_out"]
    return block, nb, gains, costs
