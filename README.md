# Propensão de Compra em E-commerce — Tech Challenge Fase 2

Pipeline de Machine Learning que estima a **propensão de compra** de uma sessão de navegação
em um e-commerce. O foco do projeto é a **engenharia de ML**: código limpo, ambiente
reprodutível com Poetry, dados e pipeline versionados com DVC, experimentos e Model Registry
no MLflow e execução containerizada com Docker.

## Problema e dataset

- **Negócio:** identificar, durante a navegação, quais sessões têm maior chance de terminar em
  compra — para priorizar ofertas, chat de vendas ou remarketing.
- **Dataset:** [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
  (UCI): 12.330 sessões, 17 atributos de navegação e o alvo binário `Revenue` (comprou ou não).
- **Desbalanceamento:** apenas ~15% das sessões compram. Por isso a métrica de seleção é a
  **PR AUC** (área sob a curva precisão × recall), e não a acurácia — um modelo que diz
  "não compra" para todos já acertaria 85%.

## Arquitetura

```mermaid
flowchart LR
    raw[(data/raw<br/>versionado no DVC)] --> preprocess
    preprocess -->|train.csv / test.csv| train
    train -->|1 run por candidato| mlflow[(MLflow Tracking)]
    train -->|model.joblib + selection.json| evaluate
    evaluate -->|test_metrics.json| register
    evaluate -->|métricas de teste| mlflow
    register -->|nova versão + alias @champion| registry[(MLflow Model Registry)]
```

| Estágio | O que faz | Saídas |
|---|---|---|
| `preprocess` | Valida o schema, remove duplicatas, converte booleanos e divide treino/teste estratificado | `data/processed/train.csv`, `test.csv` |
| `train` | Treina 3 candidatos (Regressão Logística, Random Forest, Gradient Boosting) com K-fold estratificado, registra **um run por candidato** no MLflow e escolhe o de maior PR AUC média | `models/model.joblib`, `models/selection.json`, `reports/cv_metrics.json` |
| `evaluate` | Mede o modelo escolhido no conjunto de teste e anexa as métricas ao run no MLflow | `reports/test_metrics.json` |
| `register` | Cria uma nova versão no Model Registry e move o alias **`@champion`** se o modelo não for pior que o campeão atual (gate) | `reports/registry.json` |

### Decisões de código (Clean Code)

- **Pacote em `src/`** com um módulo por responsabilidade: `config`, `data`, `features`,
  `models`, `evaluation`, `tracking`, `pipelines`, `utils`.
- **Funcional** onde há transformação de dados: a limpeza é uma composição de funções puras
  (`data/cleaning.py`), sem efeitos colaterais.
- **POO** onde há estado e variação de comportamento:
  - `ModelFactory` (padrão *Factory*): o nome do modelo no `params.yaml` vira um estimador com
    a seed injetada. Para um modelo novo basta registrá-lo, sem mexer no resto (aberto/fechado).
  - `CandidateTrainer`: validação cruzada + treino final.
  - `ExperimentTracker` e `ModelRegistry` (padrão *Facade*): só eles conhecem o MLflow.
- **Pré-processamento dentro do `Pipeline` do scikit-learn** (`ColumnTransformer`): o mesmo
  objeto é aplicado no treino, na validação cruzada (sem vazamento) e na inferência.
- **Type hints e docstrings** em todas as funções; funções curtas (até ~20 linhas);
  **Ruff** como linter/formatador.
- **Configuração separada por natureza:**
  - `configs/params.yaml`: parâmetros de modelagem, versionados e monitorados pelo DVC.
  - `.env`: infraestrutura (URI do MLflow, nomes, nível de log); só o `.env.example` vai ao Git.
- **Reprodutibilidade:** `seed` única em `params.yaml`, propagada para o split, o K-fold e
  todos os estimadores; o hash MD5 do treino é gravado como tag em cada run.

## Estrutura

```
├── configs/params.yaml        # parâmetros do pipeline (fonte única)
├── data/raw/                  # dataset bruto (.dvc no Git, conteúdo no DVC)
├── data/processed/            # gerado pelo estágio preprocess
├── models/                    # modelo escolhido e seleção (gerados)
├── reports/                   # métricas em JSON (dvc metrics)
├── src/purchase_intention/
│   ├── config/                # Settings (.env) e PipelineParams (YAML)
│   ├── data/                  # validação, limpeza funcional, split
│   ├── features/              # ColumnTransformer
│   ├── models/                # ModelFactory e CandidateTrainer
│   ├── evaluation/            # métricas
│   ├── tracking/              # MLflow Tracking e Model Registry
│   ├── pipelines/             # 1 módulo por estágio do DVC
│   └── utils/                 # IO, logging, seed e hash
├── tests/                     # pytest (unitários + pipeline ponta a ponta)
├── dvc.yaml / dvc.lock        # pipeline reprodutível
├── Dockerfile / docker-compose.yml
└── pyproject.toml / poetry.lock
```

## Como executar

### Pré-requisitos

- Python 3.12
- [Poetry](https://python-poetry.org/) 2.x
- Git
- Docker Desktop (apenas para a execução containerizada)

### 1. Instalar o ambiente

```bash
git clone <url-do-repositorio>
cd tech-challenge-purchase-intention
poetry install            # cria .venv com as dependências de produção e de desenvolvimento
cp .env.example .env      # Windows: copy .env.example .env
```

### 2. Obter os dados

Com um remote DVC configurado, basta `poetry run dvc pull`. Sem remote, baixe o
dataset da UCI, salve em `data/raw/online_shoppers_intention.csv` e registre a versão:

```bash
poetry run dvc add data/raw/online_shoppers_intention.csv
git add data/raw/online_shoppers_intention.csv.dvc data/raw/.gitignore
```

### 3. Rodar o pipeline

```bash
poetry run dvc repro          # preprocess -> train -> evaluate -> register
poetry run dvc metrics show   # métricas de CV e de teste
poetry run dvc dag            # grafo de estágios
```

O DVC só reexecuta os estágios cujas dependências (dados, código ou parâmetros) mudaram.
Para testar outros hiperparâmetros sem editar o arquivo:

```bash
poetry run dvc exp run -S train.candidates.random_forest.max_depth=8
poetry run dvc exp show
```

### 4. Ver os experimentos no MLflow

```bash
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abra <http://localhost:5000>:

- O experimento `purchase-intention` tem um run por candidato, com hiperparâmetros, métricas
  de CV (média e desvio) e o modelo.
- O run escolhido recebe também as métricas `test_*`.
- Em **Models**, o modelo `purchase-intention-classifier` tem uma versão por execução e o
  alias `@champion` aponta para a melhor.
- Para carregar o campeão: `mlflow.pyfunc.load_model("models:/purchase-intention-classifier@champion")`.

### 5. Executar com Docker

```bash
poetry run dvc repro          # (uma vez, para gerar o dvc.lock)
docker compose up --build
```

- O serviço **`mlflow`** sobe o servidor de tracking e registry em <http://localhost:5000>.
- O serviço **`pipeline`** constrói a imagem (dependências instaladas via **Poetry** em um
  build *multi-stage*, usuário não-root) e executa `dvc repro` apontando para esse servidor.

### Testes e lint

```bash
poetry run pytest --cov=purchase_intention
poetry run ruff check src tests
poetry run ruff format --check src tests
```

> **Windows com Smart App Control/antivírus corporativo:** se os executáveis do `.venv`
> (`dvc.exe`, `pytest.exe`…) forem bloqueados, chame os módulos pelo Python:
> `poetry run python -m dvc repro`, `poetry run python -m pytest`.

## Resultados

Dataset: 12.330 sessões → 12.205 após remover 125 duplicatas → 9.764 de treino e 2.441 de
teste (split estratificado, seed 42).

**Validação cruzada (5 folds estratificados, conjunto de treino)**

| Modelo | PR AUC | ROC AUC | F1 | Recall |
|---|---|---|---|---|
| Regressão Logística | 0,646 ± 0,023 | 0,899 | 0,606 | 0,752 |
| Random Forest | 0,720 ± 0,023 | 0,925 | 0,666 | 0,799 |
| **Gradient Boosting** | **0,743 ± 0,022** | **0,930** | 0,654 | 0,593 |

**Modelo campeão no teste (nunca visto no treino)** — Gradient Boosting, registrado como
versão 1 de `purchase-intention-classifier@champion`:

| PR AUC | ROC AUC | F1 | Precisão | Recall | Acurácia |
|---|---|---|---|---|---|
| 0,740 | 0,936 | 0,673 | 0,718 | 0,634 | 0,904 |

O resultado de teste ficou alinhado à validação cruzada (PR AUC 0,743 → 0,740), sinal de que
não houve sobreajuste nem vazamento.

**Leituras para o negócio**

- O modelo ordena bem as sessões: a PR AUC de 0,74 é cerca de 5× a linha de base de um
  classificador aleatório (0,155, a taxa de compra).
- No limiar padrão de 0,5, 72% das sessões sinalizadas compram, e o modelo encontra 63% dos
  compradores.
- O Random Forest com `class_weight` balanceado tem recall maior (0,80) com PR AUC um pouco
  menor. Se a área de negócio preferir não perder compradores, o próximo passo é ajustar o
  `decision_threshold` (em `configs/params.yaml`) pela curva precisão × recall, sem precisar
  retreinar.

## Autor

Henrique Baptista Vigano — RM 377252

Vídeo de apresentação (STAR): _link_
