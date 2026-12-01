# 02 · Frenagem regenerativa / ERS (MGU-K) — alocação ótima de energia

Bateria com dinâmica saturante em 3 voltas; **programação linear** (scipy `linprog`/HiGHS) decide onde gastar a energia recuperada, com sensibilidade medida por bloco (s/MJ) e volta neutra em energia.

> **Aviso honesto:** modelos de brinquedo (parâmetros não calibrados com dados reais de F1). Os números mostram *comportamentos e métodos*, não desempenho de um carro real.

**Resultados (pista rápida):** só motor a combustão 84,97 s · distribuição uniforme 83,16 s · "gastar cedo" 83,01 s · **LP otimizado 82,81 s (−2,16 s)**. Potência do K 120/250/350/500 kW → 0,96/1,73/2,16/2,61 s. Bateria acima de 2 MJ não ajuda. Eficiência ida-e-volta 0,867.

**Limitações:** sem térmica, sem limites regulatórios reais, regeneração simplificada, pista sintética. O valor está no método (LP + sensibilidade).

**Rodar:** `python run.py`


## Checagem com dados reais — `run_real.py`
Energia cinética dissipada com o freio acionado na volta de qualificação real × o simulador calibrado (Projeto 3):

| Pista | Real [MJ/volta] | Simulador [MJ/volta] |
|---|---|---|
| Australian | 7.0 | 13.1 |
| Bahrain | 11.8 | 16.8 |
| Japanese | 6.0 | 14.8 |
| Italian | 8.9 | 11.1 |
| Spanish | 10.7 | 17.5 |
| Monaco | 11.1 | 13.0 |
| Belgian | 7.3 | 16.7 |
| Mexico City | 11.5 | 12.6 |

O modelo de ERS limita a recuperação a 8,5 MJ/volta; a energia de frenagem real é da mesma ordem (6–12 MJ), mas o simulador **superestima** em média 1,5–2×. Limitações: o freio da telemetria é um sinal binário a ~3,7 Hz, a energia inclui o arrasto (limite superior) e os dados de Suzuka (freio ativo 41% da volta) parecem inconsistentes.

## Resultados (gráficos)

**Estratégias de implantação de energia**

![Estratégias de implantação de energia](outputs/01_estrategias.png)

**Potência do MGU-K e carga da bateria**

![Potência do MGU-K e carga da bateria](outputs/02_potencia_e_soc.png)

**Mapa de energia na pista**

![Mapa de energia na pista](outputs/03_mapa_energia.png)

**Valor marginal da energia (s/MJ)**

![Valor marginal da energia (s/MJ)](outputs/04_valor_marginal.png)

**Sensibilidade a bateria e potência do K**

![Sensibilidade a bateria e potência do K](outputs/05_sensibilidade.png)

**Dados reais: energia de frenagem real × simulador**

![Dados reais: energia de frenagem real × simulador](outputs_real/01_energia_frenagem_real.png)

