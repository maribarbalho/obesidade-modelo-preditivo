# Obesidade em Dados · Auditoria do modelo preditivo

**Um modelo com 83% de acurácia. Ele se sustenta fora da base de treino?**

**[Abrir o app interativo ↗](https://obesidade-modelo-preditivo-26ngqvzumexehsfeqsbkjm.streamlit.app/)**

Revisão do modelo de machine learning do Tech Challenge da Fase 4 (pós-graduação em Data Analytics, FIAP). O desafio pedia um modelo que ajudasse uma equipe médica a prever o nível de obesidade de uma pessoa. Este repositório refaz o modelo com validação correta e mostra que a acurácia original depende, sobretudo, dos registros gerados artificialmente que compõem a base.

Complementa o painel em Power BI [Obesidade em Dados](https://maribarbalho.github.io/projetos/analise-obesidade) ([repositório](https://github.com/maribarbalho/obesidade-em-dados)).

![Acurácia por recorte](reports/figures/acuracia_real_vs_sintetico.png)

## Principais resultados

Todos os números vêm de `reports/metrics.json`, gerado por `python -m obesidade.train`.

| Recorte (Random Forest, 7 níveis, validação cruzada de 5 folds) | Acurácia | Acerto em até 1 nível |
|---|---|---|
| Base inteira (2.111 registros) | **83,2%** | 92,7% |
| Só registros sintéticos (1.596) | 91,7% | 96,1% |
| Só registros reais (515) | **56,9%** | 81,9% |
| Referência: chutar sempre "peso normal" nos reais | 55,7% | — |

1. **A acurácia de 83% reproduz o estudo original**, mas mede principalmente a capacidade de reproduzir o gerador sintético. Nos registros reais, o modelo fica perto da referência de chute.
2. **O equilíbrio entre as classes é produto da geração sintética.** Todos os 287 registros de peso normal são reais; "Obesidade III" tem 3 reais e 321 sintéticos.
3. **O gerador criou padrões que não existem na população.** "Obesidade III" tem 323 mulheres e 1 homem, e todos os seus registros sintéticos "sempre comem vegetais"; "Obesidade II" tem 295 homens e 2 mulheres. Por isso o gênero aparece como a variável mais importante.
4. **Sem gênero e consumo de vegetais**, a acurácia cai de 91,7% para 87,5% nos sintéticos e quase não muda nos reais (56,9% para 56,3%).
5. **Um classificador separa registro real de sintético com AUC de 0,94** a partir das mesmas variáveis: os dois grupos são distinguíveis.
6. **Na pergunta binária (tem obesidade ou não)**, a AUC nos registros reais é 0,82, mas há só 61 casos reais de obesidade e a acurácia (87,4%) fica abaixo da de quem responde sempre "não" (88,2%). É um sinal a investigar, não um resultado clínico.

**Recomendação:** antes de qualquer uso por uma equipe médica, coletar uma base real e maior, com protocolo de amostragem conhecido, e repetir esta avaliação. Até lá, o modelo serve para estudo e demonstração.

![Recall por nível](reports/figures/recall_por_nivel.png)

## O que mudou em relação ao estudo original

| Estudo original | Esta versão |
|---|---|
| SMOTE aplicado antes do `GridSearchCV`: pontos sintéticos de um fold vazavam para os outros | SMOTE dentro de um `imblearn.Pipeline`, só no treino de cada fold (e comparado com a versão sem SMOTE) |
| Cinco classes de transformação próprias | Um `ColumnTransformer` do scikit-learn |
| XGBoost configurado com `num_class=6` para 7 classes | Classes inferidas corretamente |
| Só acurácia, precisão e recall ponderados | Acurácia balanceada, F1 macro, acerto em até um nível, versão binária e recorte real × sintético |
| Notebook com células não executadas | Código em módulos, testes, métricas geradas por um comando e notebook executado de ponta a ponta |

Mantido do original: o peso fica fora do modelo (o alvo é derivado do IMC), a variável TUE é removida e as respostas de escala são arredondadas para as opções do questionário. Os hiperparâmetros do Random Forest são os escolhidos pelo GridSearch original.

## Aplicação

O [app em Streamlit](https://obesidade-modelo-preditivo-26ngqvzumexehsfeqsbkjm.streamlit.app/) (`app/streamlit_app.py`, publicado no Streamlit Community Cloud) tem quatro abas:

- **O achado:** acerto por nível em registros reais e sintéticos e a composição da base.
- **Por que acontece:** os artefatos do gerador, o teste de sensibilidade e a importância por permutação.
- **Simulador:** probabilidades por nível e como o modelo reage a cada hábito. É uma demonstração, não um diagnóstico.
- **Método:** pipeline, correções e comparação de modelos.

## Estrutura

```
├── app/streamlit_app.py     # aplicação
├── data/obesity.csv         # base da UCI (CC BY 4.0)
├── notebooks/
│   └── auditoria_modelo.ipynb   # narrativa da análise, executada
├── reports/
│   ├── metrics.json         # todas as métricas citadas
│   └── figures/
├── src/obesidade/
│   ├── config.py            # variáveis, níveis e rótulos
│   ├── data.py              # leitura, validação e marcação real × sintético
│   ├── model.py             # pré-processamento e modelos candidatos
│   ├── evaluate.py          # métricas
│   ├── train.py             # comparação, auditoria e metrics.json
│   └── figures.py           # figuras do README
└── tests/
```

## Como reproduzir

Requer Python 3.11 ou superior.

```powershell
git clone https://github.com/maribarbalho/obesidade-modelo-preditivo.git
cd obesidade-modelo-preditivo
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt

$env:PYTHONPATH = "src"         # Linux/Mac: export PYTHONPATH=src
python -m obesidade.train       # métricas (cerca de 1 a 2 minutos)
python -m obesidade.figures     # figuras do README
pytest                          # testes
streamlit run app/streamlit_app.py
```

## Limitações

- A marcação real × sintético é uma heurística (valores fracionados). Um registro sintético que caia em valores inteiros não é detectado; os números de registros reais podem estar levemente superestimados.
- Há poucos registros reais nos níveis mais altos (11 em "Obesidade II" e 3 em "Obesidade III"): o recall desses níveis nos reais é muito instável.
- As associações aprendidas pelo modelo não são relações de causa.

## Dados

[Estimation of Obesity Levels Based On Eating Habits and Physical Condition](https://archive.ics.uci.edu/dataset/544/) (UCI Machine Learning Repository), licença CC BY 4.0. Segundo a documentação, 23% dos registros foram coletados por questionário on-line na Colômbia, no Peru e no México, e 77% gerados com SMOTE.

**Ferramentas:** Python, Pandas, scikit-learn, imbalanced-learn, XGBoost, Plotly, Streamlit, pytest.

---

**Mariana Barbalho** · [Portfólio](https://maribarbalho.github.io/) · [LinkedIn](https://www.linkedin.com/in/mariana-barbalho-619254202)
