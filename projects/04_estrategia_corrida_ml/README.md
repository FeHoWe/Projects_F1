# 04 · Estratégia de corrida com ML (degradação de pneu → pit stop)

Dados **sintéticos** com verdade conhecida (24 corridas × 20 pilotos, 26 061 voltas). Modelos: Ridge, Random Forest, XGBoost (monotônico na idade do pneu), validação GroupKFold por corrida, enumeração de estratégias e **arrependimento (regret)** contra o ótimo verdadeiro.

**Resultados:** MAE — média por composto 0,846 · Ridge 0,406 (R² 0,758) · RF 0,451 · XGB 0,440. Arrependimento médio em 8 temperaturas: **Ridge 0,30 s · XGB 0,99 s · RF 1,92 s**. Conclusão: MAE parecido, qualidade de decisão muito diferente.

**Limitações:** dados sintéticos (o Ridge ganha porque a verdade é quase linear). Há um carregador FastF1 (`fastf1_loader.py`) **NÃO TESTADO** (sem internet no desenvolvimento).

**Rodar:** `python run.py`


## Versão com dados reais (F1 2026) — `run_real.py`
Fonte testada: **TracingInsights** (21 corridas reais, 18,512 voltas limpas). Alternativas prontas, **não testadas** neste ambiente (sem rede): `--source openf1`, `--source fastf1` (ver `f1core/realdata.py`).

- **Validação cruzada por corrida inteira:** MAE média por composto 0.846 s · Ridge 0.678 · Random Forest 0.709 · XGBoost monotônico 0.674 (alvo: tempo − ritmo base da equipe na corrida).
- **Perda de pit real estimada:** ≈ 27.1 s (volta de entrada + saída vs ritmo base).
- **Estratégia (Austrália, modelo treinado sem essa corrida):** a diferença entre as melhores estratégias previstas é de centésimos de segundo — o modelo não discrimina bem a estratégia com dados reais.

**Honestidade:** com dados reais não existe "estratégia ótima verdadeira", então não há *regret*; a curva bruta idade×tempo *cai* porque mistura queima de combustível e evolução da pista (por isso o gráfico mostra também o efeito isolado). Conclusões sobre estratégia real são exploratórias.

## Resultados (gráficos)

**Comparação de modelos (dados sintéticos)**

![Comparação de modelos (dados sintéticos)](outputs/01_comparacao_modelos.png)

**Curvas de degradação**

![Curvas de degradação](outputs/02_curvas_degradacao.png)

**Melhores estratégias previstas**

![Melhores estratégias previstas](outputs/03_melhores_estrategias.png)

**Janelas de pit stop**

![Janelas de pit stop](outputs/04_janelas_de_pit.png)

**Arrependimento (regret) por modelo**

![Arrependimento (regret) por modelo](outputs/05_regret.png)

**Dados reais: efeito da idade do pneu**

![Dados reais: efeito da idade do pneu](outputs_real/01_degradacao_real.png)

**Dados reais: validação cruzada por corrida**

![Dados reais: validação cruzada por corrida](outputs_real/02_cv_real.png)

**Dados reais: estratégias previstas (Austrália 2026)**

![Dados reais: estratégias previstas (Austrália 2026)](outputs_real/03_estrategias_real.png)

