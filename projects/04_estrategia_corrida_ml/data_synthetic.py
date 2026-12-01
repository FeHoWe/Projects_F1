"""Gerador de corridas sintéticas com "verdade de campo" conhecida.

Por que sintético? Permite VALIDAR o pipeline: sabemos a estratégia realmente ótima
e podemos medir o quanto o modelo de ML se afasta dela (regret). Os mesmos modelos
rodam em dados reais via `fastf1_loader.py` (ver README).
"""
import numpy as np
import pandas as pd

COMPOUNDS = ["S", "M", "H"]
BASE = 92.0          # s, volta "limpa" com tanque vazio, pneu novo médio
FUEL_START, BURN = 105.0, 1.8   # kg, kg/volta
FUEL_COST = 0.032    # s por kg
PIT_LOSS = 21.0      # s por parada (entrada+saída+troca)
# offset de ritmo, desgaste linear [s/volta], início da "queda" (cliff), curvatura pós-cliff
TYRE = {"S": (-0.70, 0.060, 16, 0.020),
        "M": (0.00, 0.035, 26, 0.012),
        "H": (0.60, 0.022, 38, 0.008)}
MAX_STINT = {"S": 26, "M": 38, "H": 50}


def true_lap_time(compound, age, lap, temp):
    """Tempo de volta SEM ruído (age >= 1, lap >= 1)."""
    off, lin, cliff, quad = TYRE[compound]
    k_temp = 1.0 + 0.03 * (temp - 35.0)                   # pista quente degrada mais
    deg = (lin * age + quad * np.maximum(0.0, age - cliff) ** 2) * k_temp
    fuel = FUEL_COST * (FUEL_START - BURN * (lap - 1))
    return BASE + off + deg + fuel


def _random_strategy(rng, n_laps):
    n_stops = rng.choice([1, 2], p=[0.6, 0.4])
    while True:
        comps = list(rng.choice(COMPOUNDS, size=n_stops + 1))
        if len(set(comps)) < 2:
            continue                                      # regra: ≥ 2 compostos
        cuts = np.sort(rng.choice(np.arange(8, n_laps - 7), size=n_stops, replace=False))
        edges = np.r_[0, cuts, n_laps]
        lens = np.diff(edges)
        if all(l <= MAX_STINT[c] for l, c in zip(lens, comps)):
            return comps, edges


def make_dataset(n_races=14, n_drivers=20, n_laps=57, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for race in range(n_races):
        temp = float(rng.uniform(24, 46))
        race_pace = float(rng.normal(0, 0.15))
        for d in range(n_drivers):
            drv = float(rng.normal(0, 0.35))
            comps, edges = _random_strategy(rng, n_laps)
            for st, (c, a, b) in enumerate(zip(comps, edges[:-1], edges[1:])):
                for lap in range(a + 1, b + 1):
                    age = lap - a
                    t = true_lap_time(c, age, lap, temp) + drv + race_pace
                    t += rng.normal(0, 0.22)
                    if rng.random() < 0.12:               # tráfego
                        t += rng.exponential(0.5)
                    if lap == a + 1 and st > 0:
                        t += 0.0                          # volta de saída já excluída abaixo
                    rows.append((race, d, st + 1, c, age, lap, temp, t))
    df = pd.DataFrame(rows, columns=["race", "driver", "stint", "compound", "tyre_age", "lap", "track_temp", "lap_time"])
    # remove voltas de entrada/saída dos boxes (como se faz em dados reais)
    first_of_stint = df.groupby(["race", "driver", "stint"]).tyre_age.transform("min") == df.tyre_age
    last_lap = df.groupby(["race", "driver"]).lap.transform("max")
    pit_in = df.groupby(["race", "driver", "stint"]).lap.transform("max") == df.lap
    df = df[~((first_of_stint & (df.stint > 1)) | (pit_in & (df.lap < last_lap)))].reset_index(drop=True)
    return df
