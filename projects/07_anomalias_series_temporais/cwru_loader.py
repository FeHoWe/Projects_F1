"""Carregador OPCIONAL do dataset real CWRU (arquivos .mat) — NÃO TESTADO (sem internet no ambiente de desenvolvimento).
Baixe em https://engineering.case.edu/bearingdatacenter e passe o caminho do .mat.
"""
import numpy as np
from scipy.io import loadmat


def load_cwru(path, channel="DE"):
    m = loadmat(path)
    key = [k for k in m if k.endswith(f"{channel}_time")]
    if not key:
        raise KeyError(f"canal {channel} não encontrado em {path}: chaves {list(m)}")
    return m[key[0]].ravel().astype(float)          # CWRU: 12 kHz ou 48 kHz conforme o arquivo


def to_snapshots(x, n=3000):
    k = len(x) // n
    return x[: k * n].reshape(k, n)
