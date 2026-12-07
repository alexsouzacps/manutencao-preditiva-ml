# Model card: previsão de falha de máquina

## Uso pretendido
Estimar, a partir de uma leitura de sensores, a probabilidade de a máquina falhar, para
priorizar inspeções. É um apoio à decisão do time de manutenção, não um desligamento
automático.

**Fora do escopo:** máquinas diferentes da simulada na base, decisões de segurança de
pessoas, previsão de *quando* a falha vai acontecer (o modelo classifica a leitura atual).

## Dados
- AI4I 2020 Predictive Maintenance Dataset (UCI, CC BY 4.0, S. Matzka). **Sintética**: foi
  gerada para refletir uma linha de fresagem real, mas não é medição de chão de fábrica.
- 10.000 leituras, 3,39% de falhas. Divisão estratificada: 8.000 treino, 2.000 teste.
- Entradas: tipo de produto (L/M/H), temperatura do ar e do processo, rotação, torque e
  desgaste da ferramenta. Derivadas: diferença de temperatura, potência e desgaste × torque.
- Os cinco modos de falha (TWF, HDF, PWF, OSF, RNF) ficam fora das entradas: são
  conhecidos só depois da falha.

## Modelo
`HistGradientBoostingClassifier` (scikit-learn), com pesos de classe balanceados, dentro
de um pipeline que calcula as features e faz o pré-processamento. Escolhido entre cinco
candidatos por PR-AUC em validação cruzada estratificada de 5 dobras.

## Limiar de decisão
0,31, escolhido nas previsões fora da dobra do treino para minimizar o custo, com a
hipótese de que **uma falha não detectada custa 10 vezes um alarme falso**. Com outra razão
de custo, retreinar com `--missed-failure-cost` e `--false-alarm-cost`.

## Resultado no teste (2.000 leituras nunca vistas)
| Métrica | Valor |
|---|---|
| PR-AUC | 0,898 |
| ROC-AUC | 0,975 |
| Precisão / revocação (limiar 0,31) | 0,84 / 0,84 |
| Falhas detectadas | 57 de 68 |
| Alarmes falsos | 11 em 1.932 leituras normais (0,6%) |

Por modo de falha: detecta **todas** as falhas de dissipação de calor (29), potência (13) e
sobrecarga (16). Detecta **1 de 10** falhas por desgaste da ferramenta e 0 das 2 falhas
sem modo registrado.

## Limitações conhecidas
- **Desgaste da ferramenta (TWF):** na base, a ferramenta é trocada ou falha num ponto
  sorteado entre 200 e 240 min de uso. Com uma leitura isolada, o modelo não tem como saber
  qual dos dois aconteceu. Melhorar isso pede histórico da ferramenta, não um modelo maior.
- **Falha aleatória (RNF):** 0,1% de chance em qualquer leitura, por construção. Imprevisível.
- **Rótulo inconsistente:** 9 falhas sem modo e 18 modos RNF sem falha. Mantidos como estão
  e documentados em [reports/eda.md](../reports/eda.md).
- **Limiar:** no teste, o corte padrão de 0,5 teria dado custo um pouco menor (116 contra
  121, por 5 alarmes falsos a menos). O limiar foi fixado sem olhar o teste, que é o
  procedimento correto; a diferença está dentro da variação esperada com 68 falhas.
- **Calibração:** as probabilidades de um modelo treinado com pesos de classe tendem a
  superestimar o risco. Servem para ordenar e comparar com o limiar, não como frequência
  real.

## Reprodução
`python scripts/download_data.py && python -m predictive_maintenance.train` regenera o
modelo, `reports/metrics.json` e os gráficos com a mesma semente (42).
