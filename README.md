# Portfólio — Engenharia & Dados aplicados à F1 (Python)

7 projetos em Python (simulação, otimização, ML, filtros de Kalman, visão computacional, detecção de anomalias). Núcleo compartilhado em `f1core/`.

| # | Projeto | Destaque |
|---|---|---|
| 1 | Aerodinâmica ativa | −3,6 s vs melhor fixo, mesma política nas 2 pistas |
| 2 | Frenagem regenerativa/ERS | LP: −2,16 s por volta |
| 3 | Simulador de volta | validado vs solução analítica |
| 4 | Estratégia com ML | arrependimento, não só MAE |
| 5 | EKF de sideslip | RMSE 0,23° vs 1,57° |
| 6 | Visão onboard | velocidade MAPE 4,2%, horizonte 0,44 px (sintético) |
| 7 | Anomalias (LSTM-AE) | AUC 0,918, atraso 34 snapshots |

**Transparência:** os projetos 5, 6 e 7 usam dados **sintéticos** de propósito (têm verdade de campo, então dá para medir o erro). Os projetos 1–4 têm uma versão com **dados reais** de 2026 (`run_real.py`), que mostra onde os modelos de brinquedo falham. Os parâmetros dos modelos-base não são calibrados com dados reais. Fontes OpenF1, Jolpica, FastF1 e o carregador CWRU não foram testados.

`pip install -r requirements.txt` e depois `python projects/NN_.../run.py`.


## Galeria de resultados

### 01 · Aerodinâmica ativa

[![Aerodinâmica ativa](projects/01_aerodinamica_ativa/outputs/03_volta_fixo_vs_ativo.png)](projects/01_aerodinamica_ativa/README.md)

### 02 · Frenagem regenerativa (ERS)

[![Frenagem regenerativa (ERS)](projects/02_frenagem_regenerativa/outputs/01_estrategias.png)](projects/02_frenagem_regenerativa/README.md)

### 03 · Simulador de volta × volta real

[![Simulador de volta × volta real](projects/03_simulador_tempo_de_volta/outputs_real/01_velocidade_real_vs_sim.png)](projects/03_simulador_tempo_de_volta/README.md)

### 04 · Estratégia com ML (dados reais 2026)

[![Estratégia com ML (dados reais 2026)](projects/04_estrategia_corrida_ml/outputs_real/01_degradacao_real.png)](projects/04_estrategia_corrida_ml/README.md)

### 05 · EKF de deslizamento lateral

[![EKF de deslizamento lateral](projects/05_ekf_deslizamento_lateral/outputs/03_monte_carlo.png)](projects/05_ekf_deslizamento_lateral/README.md)

### 06 · Visão onboard

[![Visão onboard](projects/06_visao_computacional_onboard/outputs/01_estimativas.png)](projects/06_visao_computacional_onboard/README.md)

### 07 · Detecção de anomalias

[![Detecção de anomalias](projects/07_anomalias_series_temporais/outputs/02_escores.png)](projects/07_anomalias_series_temporais/README.md)


## Dados reais (fontes gratuitas) — `f1core/realdata.py`
| Fonte | O que dá | Status |
|---|---|---|
| **TracingInsights** (GitHub, 2018+) | voltas, pneus, clima e telemetria (velocidade, freio, acelerador, XY) por volta | ✅ testada com dados 2026 |
| **OpenF1** (REST, 2023+) | voltas, stints, telemetria ~3,7 Hz, localização | ⚠ implementada, não testada (sem rede no ambiente) |
| **Jolpica-F1** (Ergast, 1950+) | resultados, tempos de volta, pit stops | ⚠ implementada, não testada |
| **FastF1** (Python) | voltas e telemetria da transmissão oficial | ⚠ implementada, não testada |

Usadas em: projeto 1 (checagem de amplitude), 2 (energia de frenagem), 3 (calibração com pista real) e 4 (degradação e estratégia reais). Os projetos 5, 6 e 7 não usam essas fontes: a telemetria pública não tem IMU, vídeo onboard nem vibração de rolamento. Execute `python projects/NN_.../run_real.py` (4: `--source openf1|fastf1`).
