# 07 · Detecção de anomalias em séries temporais (rolamento)

> **Dados:** vibração sintética com verdade de campo; sem dados reais (CWRU/NASA IMS seriam o próximo passo).

Vibração **sintética** de rolamento (falha de pista externa em BPFO, ressonância ~3 kHz, severidade crescente, 8 execuções run-to-failure). Features (RMS, curtose, crista, bandas, envelope@BPFO) → **autoencoder LSTM (PyTorch)** × Isolation Forest × z-score. Limiar = percentil 99 da validação saudável; alarme com 3 consecutivos.

| Método | AUC | F1 | Atraso (snapshots) | Alarmes falsos |
|---|---|---|---|---|
| LSTM-AE | 0,918 | 0,897 | 34,4 | 0% |
| z-score (8 feat.) | 0,903 | 0,845 | 50,5 | 0% |
| IsolationForest | 0,894 | 0,798 | 55,9 | 0% |
| z-score (só RMS) | 0,747 | 0,662 | 94,9 | 0% |

**Limitações:** dados sintéticos (um z-score nas features certas chega perto do LSTM); precisão 1,0 porque o treino/validação saudáveis são limpos; o resultado em dados reais pode diferir. Carregador CWRU (`cwru_loader.py`) **NÃO TESTADO**.

**Rodar:** `python run.py`

## Resultados (gráficos)

**Vibração sintética e features**

![Vibração sintética e features](outputs/01_dados_features.png)

**Escores de anomalia por método**

![Escores de anomalia por método](outputs/02_escores.png)

**Comparação: AUC, atraso e alarmes falsos**

![Comparação: AUC, atraso e alarmes falsos](outputs/03_comparacao.png)

