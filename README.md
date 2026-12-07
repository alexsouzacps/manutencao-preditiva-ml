# Manutenção preditiva: previsão de falhas em máquinas industriais

Modelo de machine learning que estima, a partir das leituras de sensores de uma máquina,
a probabilidade de falha, e uma API REST que serve essas previsões.

É a primeira parte de um sistema de ponta a ponta construído como projeto prático das
minhas pós-graduações em **Machine Learning**, **Engenharia de Software** e **Cloud
Computing**:

| Repositório | Papel | Pós |
|---|---|---|
| **manutencao-preditiva-ml** (este) | Dados, modelo, avaliação e API de inferência | Machine Learning |
| *aplicação web* (próximo) | Sistema que o time de manutenção usa, consumindo esta API | Engenharia de Software |
| *infraestrutura* (depois) | Infraestrutura como código, CI/CD e deploy em nuvem | Cloud Computing |

## O problema

Uma parada não planejada custa muito mais do que uma inspeção. A pergunta que o modelo
responde é: **dada a leitura atual, esta máquina deve ser inspecionada?**

A base usada é a [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI, CC BY 4.0): 10.000 leituras de uma fresadora, com só **3,39% de falhas**. Com
classes tão desbalanceadas, acurácia não diz nada (nunca prever falha já acerta 96,6%).
Por isso a métrica principal é a **PR-AUC**, e o limiar de alerta é escolhido pelo
**custo de cada erro**.

## Resultado

No conjunto de teste (2.000 leituras separadas no início e só usadas no fim):

| Métrica | Valor |
|---|---|
| PR-AUC | **0,898** (baseline: 0,034) |
| ROC-AUC | 0,975 |
| Falhas detectadas | **57 de 68** (revocação 0,84) |
| Alarmes falsos | 11 em 1.932 leituras normais (0,6%) |

O modelo detecta **todas** as falhas por dissipação de calor, potência e sobrecarga. O
ponto fraco é a falha por desgaste da ferramenta (1 de 10), e a explicação está em
[Limitações](#limitações).

<p>
  <img src="reports/figures/pr_curve.png" width="380" alt="Curva precisão x revocação">
  <img src="reports/figures/confusion_matrix.png" width="340" alt="Matriz de confusão">
</p>

## Como foi feito

**1. Análise exploratória** ([reports/eda.md](reports/eda.md)). Achados que mudaram o
projeto:
- As falhas se concentram nos extremos de potência (torque alto com rotação baixa, e o
  inverso). Isso levou às features físicas do passo 2.
- O rótulo tem inconsistências (9 falhas sem modo, 18 falhas aleatórias sem a flag de
  falha). Mantive a base como está e documentei o efeito.
- Os cinco modos de falha (TWF, HDF, PWF, OSF, RNF) **não** podem ser entrada: só existem
  depois da falha. Usá-los seria vazamento do alvo, e o modelo pareceria perfeito sem ser.

<img src="reports/figures/eda_speed_torque.png" width="480" alt="Rotação x torque">

**2. Features baseadas na física da falha** ([features.py](src/predictive_maintenance/features.py)).
A documentação da base descreve como cada falha surge. Em vez de esperar que o modelo
redescubra isso, entreguei as grandezas prontas: diferença de temperatura, potência
mecânica (torque × velocidade angular) e desgaste × torque. Elas ficam **dentro do
pipeline**, então treino e API calculam tudo do mesmo jeito.

Ablação ([scripts/ablation.py](scripts/ablation.py)), PR-AUC na validação cruzada:

| Modelo | Só sensores | Com features físicas | Ganho |
|---|---|---|---|
| Regressão logística | 0,441 | 0,459 | +0,018 |
| Random forest | 0,747 | 0,893 | **+0,146** |
| Gradient boosting | 0,800 | 0,894 | +0,094 |
| Rede neural (MLP) | 0,539 | 0,709 | **+0,170** |

**3. Comparação de modelos** ([models.py](src/predictive_maintenance/models.py)). Cinco
candidatos sob as mesmas condições, validação cruzada estratificada de 5 dobras:

| Modelo | PR-AUC (média ± desvio) |
|---|---|
| Gradient boosting (histograma) | **0,894 ± 0,018** |
| Random forest | 0,893 ± 0,025 |
| Rede neural (MLP 64-32) | 0,709 ± 0,041 |
| Regressão logística | 0,459 ± 0,042 |
| Baseline (proporção da classe) | 0,034 |

Gradient boosting e random forest empatam dentro do desvio. O gradient boosting ganhou
pela menor variação entre as dobras.

**4. Limiar pelo custo do erro** ([evaluation.py](src/predictive_maintenance/evaluation.py)).
Com a hipótese de que **deixar passar uma falha custa 10 vezes um alarme falso**, o limiar
de menor custo nas previsões fora da dobra é **0,31**, e não o 0,5 padrão. A razão de custo
é um parâmetro do treino, porque quem define isso é o negócio.

**5. Avaliação final no teste e explicação.** A importância por permutação mostra torque,
temperatura do ar e rotação como as variáveis que mais pesam.

<img src="reports/figures/permutation_importance.png" width="420" alt="Importância por permutação">

**6. API** ([api.py](src/predictive_maintenance/api.py)). FastAPI com validação de entrada
(limites físicos por campo), previsão unitária e em lote, versão do modelo em cada
resposta e documentação OpenAPI automática.

## Limitações

- **Desgaste da ferramenta:** na base, a ferramenta é trocada ou falha num ponto sorteado
  entre 200 e 240 min de uso. Com uma leitura isolada, nenhum modelo sabe qual dos dois
  vai acontecer. A melhora real viria do histórico de uso da ferramenta, não de um modelo
  maior.
- **Falha aleatória (RNF):** 0,1% de chance em qualquer leitura, por construção.
  Imprevisível por definição.
- **Base sintética:** reflete uma linha real, mas não é medição de chão de fábrica.
- Detalhes, incluindo o efeito do limiar no teste e a calibração das probabilidades, no
  [model card](docs/model_card.md).

## Como rodar

Requer Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt

python scripts/download_data.py                        # baixa a base da UCI
python scripts/eda.py                                  # análise exploratória
python -m predictive_maintenance.train                 # treina, avalia e salva o modelo
python scripts/ablation.py                             # opcional: ablação das features
uvicorn predictive_maintenance.api:app --app-dir src   # sobe a API
```

Documentação interativa da API em http://127.0.0.1:8000/docs.

**Com Docker** (a imagem baixa a base e treina dentro do build):

```bash
docker build -t manutencao-preditiva-api .
docker run -p 8000:8000 manutencao-preditiva-api
```

**Exemplo de chamada:**

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"type":"L","air_temp_k":298.9,"process_temp_k":309.1,"rotational_speed_rpm":2861,"torque_nm":4.6,"tool_wear_min":143}'
```
```json
{"failure_probability": 0.9998, "alert": true, "threshold": 0.31, "model_version": "0.1.0+..."}
```

(Rotação alta com torque baixo: potência de ~1,4 kW, abaixo do mínimo de 3,5 kW.)

**Testes:** `pytest`. Rodam sobre uma base sintética gerada no próprio teste, sem
download, e cobrem dados, features, métricas, treino de ponta a ponta e API (incluindo
entradas inválidas). O CI roda lint, testes, build da imagem e um smoke test da API.

## Estrutura

```
src/predictive_maintenance/
  data.py        carga, padronização das colunas, separação entre entrada e alvo
  features.py    features físicas (transformer do scikit-learn)
  models.py      os cinco candidatos, com o mesmo pré-processamento
  evaluation.py  métricas e escolha do limiar por custo
  train.py       treino de ponta a ponta; gera modelo, métricas e gráficos
  predict.py     carrega o artefato e prevê
  api.py         API FastAPI
scripts/         download da base, análise exploratória, ablação
reports/         eda.md, metrics.json, comparação de modelos e figuras
docs/            model card
tests/           pytest
```

## O que cada módulo da pós virou no código

| Módulo da pós em Machine Learning | Onde está |
|---|---|
| Aprendizagem de Máquinas | Pipeline de classificação supervisionada em [train.py](src/predictive_maintenance/train.py) |
| Linguagens de Programação para IA | Python com pandas, scikit-learn e FastAPI, empacotado e testado |
| Redes Neurais e Aprendizagem Profunda | MLP em [models.py](src/predictive_maintenance/models.py), e a ablação mostrando que ela é a que mais depende de boas features |
| Análise Preditiva e Machine Learning | Limiar escolhido pelo custo do erro em [evaluation.py](src/predictive_maintenance/evaluation.py) |
| Big Data, IA e Cloud Computing | Imagem Docker reproduzível e API pronta para nuvem (deploy no repositório de infraestrutura) |
| Novas Tecnologias para a Gestão da Informação | API REST com OpenAPI e artefatos versionados ([metrics.json](reports/metrics.json)) |
| Introdução à Mineração de Dados | Análise exploratória e inconsistências do rótulo em [eda.md](reports/eda.md) |
| Aprendizado de Máquina e Algoritmos | Comparação de algoritmos lineares, árvores, boosting e rede neural com validação cruzada estratificada |
| Implantação do Business Intelligence | Relatórios e gráficos em [reports/](reports/); o painel para o usuário final vem na aplicação web |

## Créditos

Base: S. Matzka, *Explainable Artificial Intelligence for Predictive Maintenance
Applications*, 2020. UCI Machine Learning Repository, licença CC BY 4.0.

Autor: Alex Ferreira de Souza.
