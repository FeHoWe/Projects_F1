"""Gerador sintético de vibração de rolamento (falha de pista externa com severidade crescente).

Cada "snapshot" é um trecho de vibração de 0,25 s a 12 kHz. Saudável: ruído + harmônicos do eixo.
Com falha: impulsos periódicos na frequência BPFO excitando uma ressonância estrutural (~3 kHz),
amplitude crescente com o tempo. Dados SINTÉTICOS: serve para comparar métodos, não prova desempenho real.
"""
import numpy as np
from scipy import signal

FS = 12000; N = 3000; SHAFT_HZ = 30.0; BPFO = 107.0; RES_HZ = 3000.0


def snapshot(rng, severity=0.0, load=1.0):
    t = np.arange(N) / FS
    x = 0.5 * load * np.sin(2 * np.pi * SHAFT_HZ * t) + 0.2 * np.sin(2 * np.pi * 2 * SHAFT_HZ * t + 1.0)
    x += rng.normal(0, 0.35, N)
    if severity > 0:
        period = FS / BPFO
        pos = np.arange(rng.uniform(0, period), N, period)
        pos = (pos + rng.normal(0, 0.01 * period, len(pos))).astype(int)
        pos = pos[(pos >= 0) & (pos < N)]
        imp = np.zeros(N); imp[pos] = severity * rng.uniform(0.7, 1.3, len(pos))
        tk = np.arange(0, 0.012, 1 / FS)
        ring = np.exp(-tk * 900) * np.sin(2 * np.pi * RES_HZ * tk)
        x += np.convolve(imp, ring)[:N]
    return x


def make_run(seed, n_snap=600, onset=400, growth=0.012):
    """Run-to-failure: [0,onset) saudável; depois severidade cresce linearmente. Retorna sinais, rótulos."""
    rng = np.random.default_rng(seed)
    load = 1.0 + 0.1 * np.sin(np.arange(n_snap) / 60.0 + rng.uniform(0, 6))   # variação lenta de carga
    sev = np.clip((np.arange(n_snap) - onset) * growth, 0, None)
    X = np.stack([snapshot(rng, s, l) for s, l in zip(sev, load)])
    return X, (np.arange(n_snap) >= onset).astype(int), sev


def features(X):
    """RMS, curtose, fator de crista e energia em 4 bandas + energia do envelope em BPFO."""
    from scipy.stats import kurtosis
    out = []
    bands = [(10, 500), (500, 2000), (2000, 4000), (4000, 6000)]
    sos_env = signal.butter(4, [2000, 4500], btype="band", fs=FS, output="sos")
    f = np.fft.rfftfreq(N, 1 / FS)
    for x in X:
        rms = np.sqrt(np.mean(x ** 2))
        S = np.abs(np.fft.rfft(x * np.hanning(N))) ** 2 / N
        be = [np.log10(S[(f >= a) & (f < b)].sum() + 1e-9) for a, b in bands]
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos_env, x))); env -= env.mean()
        E = np.abs(np.fft.rfft(env * np.hanning(N))) / N
        e_bpfo = np.log10(E[(f > BPFO - 4) & (f < BPFO + 4)].sum() + 1e-9)
        out.append([rms, kurtosis(x), np.max(np.abs(x)) / rms, *be, e_bpfo])
    return np.array(out)

FEATURE_NAMES = ["RMS", "curtose", "fator_crista", "E_10-500", "E_500-2k", "E_2k-4k", "E_4k-6k", "env@BPFO"]
