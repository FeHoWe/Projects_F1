# 06 · Visão computacional em vídeo onboard (OpenCV)

> **Dados:** vídeo sintético com verdade de campo conhecida; sem vídeo real.

Fluxo óptico Lucas-Kanade piramidal (grade regular, checagem forward-backward) + geometria de plano de solo: **guinada** (campo distante), **horizonte/arfagem** (detecção por quadro) e **velocidade** (inversão exata com a arfagem removida). Vídeo **sintético** com verdade conhecida (640×360, 30 fps, 14 s).

**Resultados:** guinada RMSE 0,0005 rad/s · horizonte RMSE 0,44 px · velocidade RMSE 2,65 m/s (MAPE 4,2%) · pico de frenagem estimado −16,6 m/s² (verdadeiro −19,3). Ignorar a arfagem: MAPE 9,2%; horizonte integrado só do fluxo (com deriva): 25,6%.

**Como o horizonte ficou robusto:** o horizonte é previsto pelo fluxo do campo distante e refinado numa janela de ±8 px (antes: busca ampla, que travava em bordas falsas). Resultado: erro de 1,3 → 0,44 px e tolerância a desfoque até σ=2 px.

**Limitações (medidas, ver `03_limitacoes.png`):**
- **Calibração** é o maior risco: ±10% na altura da câmera ou na focal → MAPE 6–13%; ±20% → 15–23%.
- **Desfoque forte** (σ=3 px) quebra o rastreamento (MAPE 60%); até σ=2 px tudo bem. Ruído tolerado até σ=12 (MAPE 4,8%).
- Viés de −1,8 m/s (subestima um pouco) e poucos pontos de solo em alguns quadros (mínimo 2).
- Vídeo sintético; em vídeo real a escala exige calibrar f e h.

**Rodar:** `python run.py` (gera o vídeo, ~2 min) · seu vídeo: `python analyze_video.py v.mp4 --f 900 --h 0.9`

## Resultados (gráficos)

**Velocidade, guinada e horizonte estimados × verdade**

![Velocidade, guinada e horizonte estimados × verdade](outputs/01_estimativas.png)

**Quadros com fluxo óptico rastreado**

![Quadros com fluxo óptico rastreado](outputs/02_quadros_fluxo.png)

**Limitações: calibração, ruído e desfoque**

![Limitações: calibração, ruído e desfoque](outputs/03_limitacoes.png)

