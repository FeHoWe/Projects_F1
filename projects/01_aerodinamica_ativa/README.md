# 01 · Aerodinâmica ativa (modo X/Z) em simulação de volta

Asas com ângulo variável (modo **X**: baixo arrasto / **Z**: alta pressão aerodinâmica) controladas por curvatura da pista, com atraso de atuador de 0,4 s.

> **Aviso honesto:** modelos de brinquedo (parâmetros não calibrados com dados reais de F1). Os números mostram *comportamentos e métodos*, não desempenho de um carro real.

**O que tem:** modelo de asa (ClA/CdA, estol, arrasto induzido), simulador quasi-estático de ponto-massa (`f1core/`), política de modo por raio/antecipação, comparação fixo × ativo em duas pistas.

**Resultados (pista rápida, 5,3 km):** melhor ajuste fixo (λ=0,425) 84,94 s → ativo 81,37 s (**−3,57 s**). Pista travada: 52,07 → 51,90 s (−0,17 s). Vmax: X 353,8 km/h × Z 282,5 km/h.

**Checagens de robustez:**
- **Generalização:** a mesma política (raio 200 m, antecipação 50 m) foi a melhor nas duas pistas, então o ganho não é sobreajuste a uma pista.
- **Atuador:** o ganho cai de 3,68 s (τ=0) para 3,57 s (0,4 s) e 2,95 s (1,2 s) — ver `06_sensibilidade_atraso.png`.

**Como ler os números:** "ativo sem atraso" usa a mesma política binária (X/Z), por isso pode empatar ou perder para a versão com atraso (o atraso suaviza o comando). O ganho de ~3,6 s é de um modelo de brinquedo (sem balanço aerodinâmico, sem transição de ar real, pista sintética): vale a ordem de grandeza e o método, não o valor absoluto.

**Rodar:** `python run.py` → `outputs/`


## Checagem com dados reais — `run_real.py`
A telemetria real de qualificação 2026 tem velocidades máximas de 289–350 km/h. Reduzindo a amplitude do efeito X↔Z do modelo (fator f), o ganho da aero ativa **cai de 3.57 s para 1.05 s** quando a diferença de Vmax entre modos cai de 57 para 15 km/h e para 0.51 s com 7 km/h. **O ganho de ~3,6 s é, portanto, um limite superior do modelo-base**; com um efeito mais modesto, o ganho é bem menor. Fonte: TracingInsights (testada).

## Resultados (gráficos)

**Coeficientes aerodinâmicos e eficiência (L/D) pelo nível λ**

![Coeficientes aerodinâmicos e eficiência (L/D) pelo nível λ](outputs/01_mapa_aero.png)

**Velocidade máxima e velocidade de curva**

![Velocidade máxima e velocidade de curva](outputs/02_vmax_curva.png)

**Volta: melhor ajuste fixo × aero ativa**

![Volta: melhor ajuste fixo × aero ativa](outputs/03_volta_fixo_vs_ativo.png)

**Política ativa: tempo de volta por raio e antecipação**

![Política ativa: tempo de volta por raio e antecipação](outputs/04_politica_heatmap.png)

**Mapa da pista e traço de velocidade**

![Mapa da pista e traço de velocidade](outputs/05_mapa_e_velocidade.png)

**Sensibilidade ao atraso do atuador**

![Sensibilidade ao atraso do atuador](outputs/06_sensibilidade_atraso.png)

**Checagem com dados reais: velocidade máxima e ganho × amplitude do efeito**

![Checagem com dados reais: velocidade máxima e ganho × amplitude do efeito](outputs_real/01_checagem_real.png)

