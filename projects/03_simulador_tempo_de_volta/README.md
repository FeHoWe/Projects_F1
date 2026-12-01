# 03 · Simulador de tempo de volta (quasi-estático) com validação

Ponto-massa com 3 passadas (limite de curva por bisseção vetorizada, aceleração limitada por potência/tração, frenagem reversa), sensibilidade a carga do pneu e elipse de atrito.

> **Aviso honesto:** modelos de brinquedo (parâmetros não calibrados com dados reais de F1). Os números mostram *comportamentos e métodos*, não desempenho de um carro real.

**Validação:** velocidade em curva vs solução analítica ~2e-12; círculo 0,04%; balanço de energia 1,6e-16; convergência de malha (20 m→1 m: 83,67→85,18 s). Uso máx. da elipse 1,055 em ds=5 m (→1,010 em ds=1 m: erro de discretização). g-g: lateral ~4,0 g, freio ~4,7 g, aceleração ~1,25 g.

**Setup ótimo:** rápida 4,5°/13,5° (84,94 s); travada 14,2°/28,0° (52,07 s). Setup cruzado custa 0,76 s / 1,18 s.

**Limitação:** vale plano frente/trás porque o balanço do carro não é modelado.

**Rodar:** `python run.py`


## Versão com dados reais (F1 2026) — `run_real.py`
A pista é reconstruída do **XY da telemetria real** da volta mais rápida da qualificação (`f1core.track.track_from_xy`) e a velocidade real vira alvo de calibração (potência equivalente, ClA e CdA; mu fixo porque ClA e mu são quase intercambiáveis). Calibrado só em Melbourne: potência 599 kW, ClA 5.3, CdA 1.41.

| Pista | Volta real [s] | Erro simulador padrão [s] | Erro calibrado em Melbourne [s] | Erro reajustado na pista [s] |
|---|---|---|---|---|
| Australian | 78.52 | +4.54 | -0.15 | -0.15 |
| Bahrain | 95.13 | +3.05 | -3.25 | -2.40 |
| Japanese | 88.78 | +5.13 | -0.61 | +3.24 |
| Italian | 81.79 | +0.41 | -3.54 | -2.37 |
| Spanish | 91.82 | +2.16 | -4.57 | -3.35 |
| Monaco | 72.05 | -4.01 | -7.74 | -1.99 |

**Leitura honesta:** o ajuste reproduz a pista usada (Melbourne, erro < 0,2 s) mas **não generaliza** (−3 a −8 s nas outras pistas). Mesmo reajustando em cada pista, o erro de tempo fica entre −3,4 e +0 s (a calibração só ajusta 3 parâmetros): os parâmetros aerodinâmicos dependem da pista, e o modelo de ponto-massa não captura balanço, térmica de pneu nem ERS. O RMSE de velocidade fica em ~15–25 km/h na maioria das pistas e é alto em Suzuka (reconstrução do XY de um circuito em "8" é pior). Fontes: TracingInsights (testada); OpenF1/FastF1 (não testadas).

## Resultados (gráficos)

**Diagrama g-g e velocidade**

![Diagrama g-g e velocidade](outputs/01_gg_e_velocidade.png)

**Sensibilidade dos parâmetros (tornado)**

![Sensibilidade dos parâmetros (tornado)](outputs/02_sensibilidade_tornado.png)

**Otimização do setup aerodinâmico**

![Otimização do setup aerodinâmico](outputs/03_otimizacao_setup.png)

**Delta de tempo entre setups**

![Delta de tempo entre setups](outputs/04_delta_tempo.png)

**Dados reais: velocidade de Melbourne, real × simulador**

![Dados reais: velocidade de Melbourne, real × simulador](outputs_real/01_velocidade_real_vs_sim.png)

**Pistas reconstruídas da telemetria real**

![Pistas reconstruídas da telemetria real](outputs_real/02_pistas_reais.png)

**Dados reais: a calibração generaliza entre pistas?**

![Dados reais: a calibração generaliza entre pistas?](outputs_real/03_generalizacao.png)

