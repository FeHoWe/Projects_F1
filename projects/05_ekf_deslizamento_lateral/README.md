# 05 · EKF para ângulo de deslizamento lateral (sideslip)

> **Dados:** simulação (modelo bicicleta + Pacejka) com verdade de campo conhecida; sem dados reais.

Modelo bicicleta com pneus Pacejka; EKF dinâmico clássico × **EKF de fusão** (processo cinemático + medição dinâmica com baixa confiança), forma de Joseph, jacobianas numéricas, Monte Carlo e varredura de erro de rigidez.

**Resultados (slalom 30 m/s, 30 execuções) — RMSE de β:** fusão **0,23°** · EKF dinâmico 1,57° · malha aberta 1,11° · cinemático 4,70° (pior 14,2°). Robustez a erro de rigidez 0–40%: fusão 0,09–0,66°.

**Limitações:** o EKF dinâmico clássico perdeu para a malha aberta por descasamento do modelo de pneu — por isso a fusão. Parâmetros de ruído sintonizados em *outra* manobra (0,4 Hz). NIS médio 0,1 (conservador, R inflado). Dados simulados.

**Rodar:** `python run.py`

## Resultados (gráficos)

**Estimativa do ângulo de deslizamento β**

![Estimativa do ângulo de deslizamento β](outputs/01_estimativa_beta.png)

**Estimativa do bias do giroscópio**

![Estimativa do bias do giroscópio](outputs/02_bias_giroscopio.png)

**Monte Carlo (30 execuções)**

![Monte Carlo (30 execuções)](outputs/03_monte_carlo.png)

**Robustez ao erro do modelo de pneu**

![Robustez ao erro do modelo de pneu](outputs/04_robustez_modelo.png)

