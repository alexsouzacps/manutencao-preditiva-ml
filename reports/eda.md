# Análise exploratória da base AI4I 2020

Gerado por `scripts/eda.py`.

## Tamanho e desbalanceamento

- 10.000 leituras e 17 colunas (com as derivadas); valores ausentes: 0.
- Falhas: 339 (3,39%). Um modelo que nunca prevê falha acertaria mais de 96% e seria inútil: por isso a métrica principal é PR-AUC.

Proporção por tipo de produto (L = baixa, M = média, H = alta qualidade):

| Tipo | Leituras | Taxa de falha |
|---|---|---|
| H | 1003 | 2,09% |
| L | 6000 | 3,92% |
| M | 2997 | 2,77% |

## Modos de falha

| Modo | Ocorrências |
|---|---|
| TWF desgaste da ferramenta | 46 |
| HDF dissipação de calor | 115 |
| PWF potência | 95 |
| OSF sobrecarga | 98 |
| RNF aleatória | 19 |

Os modos **não** entram no modelo: só são conhecidos depois da falha (seria vazamento do alvo).

## Inconsistências do rótulo

- Falha marcada sem nenhum modo: 9 linhas.
- Modo marcado sem falha: 18 linhas (todas RNF: 18).
- A RNF é, por definição da base, aleatória (0,1% de chance em qualquer leitura). Nenhum modelo consegue prevê-la a partir dos sensores: é um teto natural da revocação.

Decisão: manter o rótulo `machine_failure` como está, sem "corrigir" a base, e documentar o efeito na avaliação.

## Distribuições: com e sem falha

![Distribuições](figures/eda_distributions.png)

## Regiões de falha

Rotação x torque, com as falhas em destaque. As falhas se concentram nos extremos de potência (torque alto com rotação baixa, e o inverso), que é o mecanismo da PWF. Isso motivou as features derivadas `power_w`, `temp_diff_k` e `strain_min_nm` (ver `src/predictive_maintenance/features.py`).

![Rotação x torque](figures/eda_speed_torque.png)
