# Plataforma de Classificação de Campanhas Bancárias com MLflow, FastAPI e Validação Estrutural

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge&logo=xgboost&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![MLflow](https://img.shields.io/badge/mlflow-%23d9ead3.svg?style=for-the-badge&logo=mlflow&logoColor=blue)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Pandera](https://img.shields.io/badge/Pandera-3B82F6?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-%23ffffff.svg?style=for-the-badge&logo=pytest&logoColor=2f9fe3)

Solução de Engenharia de Machine Learning para predição de subscrição de depósito a prazo utilizando o conjunto de dados **Bank Marketing (UCI / Banco de Portugal)**, integrando validação estrutural rigorosa (**Pydantic v2** e **Pandera**), treinamento comparativo com rastreamento no **MLflow**, API REST em **FastAPI**, empacotamento **Docker** e desenho arquitetural para nuvem.

---

## 1. Contexto e Dados

Em instituições financeiras, campanhas ativas de telemarketing para oferta de depósitos a prazo envolvem elevado custo operacional, pressão sobre equipes de atendimento e desgaste no relacionamento com clientes quando realizadas sem priorização adequada. Nesse cenário, modelos de aprendizado de máquina permitem estimar, previamente ao contato, a probabilidade de adesão de cada cliente a partir de seu perfil cadastral, histórico de campanhas anteriores e contexto macroeconômico.

Entretanto, a transposição de um modelo preditivo para um ambiente produtivo exige mais do que o ajuste de algoritmos em cadernos exploratórios. Sem engenharia de software e práticas de MLOps, sistemas de inferência ficam expostos a falhas silenciosas, resultados não reprodutíveis e métricas artificialmente infladas. Por esse motivo, este projeto estrutura um fluxo completo orientado a três desafios centrais:

- **Prevenção de *Data Leakage*:** o atributo `duration` (duração da chamada em segundos) exerce forte correlação com o desfecho, mas só passa a existir após o encerramento da ligação. Para viabilizar predições realistas pré-contato, a variável é descartada no treinamento e explicitamente bloqueada no contrato da API (`extra="forbid"`).
- **Desbalanceamento de classes:** apenas **11,27%** dos contatos históricos resultam em subscrição positiva (`yes`). A simples otimização por acurácia favoreceria a classe majoritária (`no`), razão pela qual todos os classificadores utilizam ponderação de classes e são avaliados por *F1-Score*, *Precisão*, *Recall* e *ROC-AUC*.
- **Integridade de contratos e reprodutibilidade:** dados recebidos em produção podem conter categorias desconhecidas, valores fora de faixa, formatos numéricos inválidos ou inconsistências históricas de campanha. A combinação de contratos declarativos (**Pydantic v2** e **Pandera**), rastreamento experimental (**MLflow**) e empacotamento imutável (**Docker**) assegura previsibilidade entre treino e inferência.

O conjunto de dados `data/raw/bank-additional-full.csv` (UCI / Banco de Portugal) reúne **41.188** registros brutos coletados entre maio de 2008 e novembro de 2010. Após a remoção de **12** registros duplicados exatos, obtêm-se **41.176** instâncias únicas, particionadas de forma estratificada pela variável alvo (`random_state = 42`) em **32.940** amostras de treinamento (`80%`) e **8.236** amostras de teste (`20%`).

<details>
<summary><strong>Dicionário de variáveis do dataset (19 atributos preditivos + alvo)</strong></summary>

| Variável | Tipo | Descrição | Domínio |
| :--- | :--- | :--- | :--- |
| `age` | Int | Idade do cliente em anos | 17 a 100 |
| `job` | Str | Ocupação profissional | 12 categorias (`admin.`, ..., `unknown`) |
| `marital` | Str | Estado civil | `divorced`, `married`, `single`, `unknown` |
| `education` | Str | Nível de escolaridade | 8 categorias (`basic.4y`, ..., `unknown`) |
| `default` | Str | Possui crédito em inadimplência | `no`, `yes`, `unknown` |
| `housing` | Str | Possui financiamento habitacional | `no`, `yes`, `unknown` |
| `loan` | Str | Possui empréstimo pessoal | `no`, `yes`, `unknown` |
| `contact` | Str | Canal de comunicação | `cellular`, `telephone` |
| `month` | Str | Mês do último contato | `jan` a `dec` |
| `day_of_week` | Str | Dia útil do último contato | `mon`, `tue`, `wed`, `thu`, `fri` |
| `campaign` | Int | Contatos na campanha atual | 1 a 100 |
| `pdays` | Int | Dias desde o contato anterior (`999` = sem contato) | 0 a 999 |
| `previous` | Int | Contatos anteriores à campanha atual | 0 a 50 |
| `poutcome` | Str | Resultado da campanha anterior | `failure`, `nonexistent`, `success` |
| `emp.var.rate` | Float | Taxa de variação do emprego | `-10.0` a `10.0` |
| `cons.price.idx` | Float | Índice de preços ao consumidor | `80.0` a `120.0` |
| `cons.conf.idx` | Float | Índice de confiança do consumidor | `-100.0` a `0.0` |
| `euribor3m` | Float | Taxa Euribor de 3 meses | `0.0` a `20.0` |
| `nr.employed` | Float | Número de empregados | `4000.0` a `6000.0` |
| `y` | Str | Subscrição de depósito a prazo (alvo) | `no` / `yes` |

</details>

---

## 2. Arquitetura da Solução

```mermaid
flowchart LR
    Data["bank-additional-full.csv\n(41.176 registros limpos)"] --> ValTrain["Pandera\n(Contrato de Treino)"]
    ValTrain --> Train["Pipeline Scikit-Learn\n(LR | RF | XGBoost)"]
    Train --> MLflow["MLflow Local\n(sqlite:///mlflow.db)"]
    Train --> Artifact["models/model.joblib\n(random_forest)"]

    Client["Requisição JSON"] --> API["FastAPI\n(Pydantic v2 + Pandera)"]
    API -->|Inválido| Err["HTTP 422"]
    Artifact --> API
    API -->|Válido| Resp["Predição + Probabilidade"]
```

---

## 3. Modelagem, Rastreamento e Validação Estrutural

### 3.1. Comparação de modelos no MLflow (`bank-marketing-triage`)

O pré-processamento utiliza `ColumnTransformer` (`StandardScaler` nas 9 variáveis numéricas e `OneHotEncoder(handle_unknown="ignore")` nas 10 categóricas) dentro de um `Pipeline`, com balanceamento de classes (`class_weight="balanced"` / `scale_pos_weight`). Todos os experimentos, parâmetros, métricas e assinaturas são registrados em `sqlite:///mlflow.db`:

| Modelo | Accuracy | Precision | Recall | F1 (`yes`) | F1 Macro | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.8303 | 0.3591 | 0.6455 | 0.4615 | 0.6804 | 0.8002 |
| **`random_forest` (selecionado)** | **0.8541** | **0.4062** | **0.6390** | **0.4966** | **0.7057** | **0.8143** |
| `xgboost` | 0.8471 | 0.3930 | 0.6552 | 0.4913 | 0.7007 | 0.8099 |

- **Artefatos gerados:** `models/model.joblib` e `models/metadata.json` (`mlflow_run_id`: `df9bc9d6d370493dbcad399a44bc76bf`).

### 3.2. Dupla camada de contratos de dados

1. **Pydantic v2 (`src/api/schemas.py`):** tipagem estrita via `Literal`, limites numéricos, bloqueio de `NaN`/`Inf`, rejeição de campos não previstos (`extra="forbid"`) e `@model_validator` impondo consistência histórica (`previous == 0` ⇔ `poutcome == "nonexistent"` e `pdays == 999`).
2. **Pandera (`src/validation/schemas.py`):** validação tabular (`DataFrameSchema`) aplicada antes do treinamento e durante a inferência, retornando HTTP `422 Unprocessable Entity` estruturado em caso de violação.

---

## 4. API REST e Execução

### 4.1. Endpoints disponíveis (Swagger em `/docs`)

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/health` | Status de disponibilidade da API e carregamento do modelo |
| `GET` | `/model/info` | Metadados, métricas de avaliação e `mlflow_run_id` ativo |
| `POST` | `/predict` | Classificação unitária com validação estrutural completa |
| `POST` | `/predict/batch` | Classificação em lote (1 a 1.000 registros por requisição) |

<details>
<summary><strong>Exemplo de payload JSON para <code>POST /predict</code></strong></summary>

```json
{
  "age": 42,
  "job": "admin.",
  "marital": "married",
  "education": "university.degree",
  "default": "no",
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "month": "aug",
  "day_of_week": "thu",
  "campaign": 1,
  "pdays": 999,
  "previous": 0,
  "poutcome": "nonexistent",
  "emp.var.rate": 1.4,
  "cons.price.idx": 93.444,
  "cons.conf.idx": -36.1,
  "euribor3m": 4.965,
  "nr.employed": 5228.1
}
```

</details>

### 4.2. Criação do ambiente local e execução

```powershell
# Criação e ativação do ambiente virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Criação e ativação do ambiente virtual (Linux / macOS)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```powershell
# 1. Treinar modelos e registrar experimentos no MLflow local
.\.venv\Scripts\python.exe -m src.training.train

# 2. Iniciar interface web do MLflow (http://127.0.0.1:5000)
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 3. Iniciar API FastAPI (http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe src.api.main:app --host 0.0.0.0 --port 8000

# 4. Executar suíte de testes automatizados (11 testes)
.\.venv\Scripts\python.exe -m pytest -v
```

### 4.3. Execução via Docker e Docker Compose

```bash
# Construir e iniciar os serviços de API (8000) e MLflow UI (5000)
docker compose up --build

# Ou construir e executar apenas o contêiner não-root da API
docker build -t bank-marketing-api:latest .
docker run -p 8000:8000 bank-marketing-api:latest
```

---

## 5. Arquitetura Teórica de Deploy em Nuvem

Para implantação elástica em produção (referência **AWS**, equivalente em **GCP Cloud Run + Cloud SQL + GCS** ou **Azure Container Apps + Azure SQL + Blob Storage**):

```mermaid
flowchart LR
    Client["Clientes / CRM"] --> WAF["AWS WAF + ALB (TLS)"]
    WAF --> ECS["ECS Fargate\nContêineres FastAPI (Auto Scaling)"]
    ECS --> S3["Amazon S3\n(Artefatos e Modelos)"]
    ECS --> Logs["CloudWatch Logs & Metrics"]

    subgraph MLOps ["Treinamento e Tracking"]
        CI["CI/CD & Retreino\n(GitHub Actions)"] --> MLflowSrv["MLflow Server\n(ECS Service)"]
        MLflowSrv --> RDS["Amazon RDS PostgreSQL"]
        MLflowSrv --> S3
    end
```

1. **Borda e Segurança:** *Application Load Balancer* com terminação TLS e *AWS WAF* filtrando tráfego malformado antes da camada de aplicação.
2. **Computação Elástica:** Imagem armazenada no **Amazon ECR** e executada em **AWS ECS Fargate** com *Auto Scaling* baseado em CPU/RPS e sonda no endpoint `/health`.
3. **MLflow Remoto:** Substituição do SQLite local por **Amazon RDS (PostgreSQL)** como *Backend Store* e **Amazon S3** como *Artifact Store* para versionamento centralizado.
4. **CI/CD:** Esteira automatizada executando validação de contratos, `pytest`, análise de imagem Docker e implantação *blue-green* com reversão automática.

---

## 6. Estrutura do Repositório

```text
.
├── Dockerfile                  # Contêiner não-root de produção com HEALTHCHECK
├── docker-compose.yml          # Orquestração local da API e do MLflow UI
├── .dockerignore
├── requirements.txt            # Dependências do projeto
├── LICENSE                     # Licença MIT
├── README.md
├── data/raw/
│   ├── bank-additional-full.csv
│   └── bank-additional-names.txt
├── models/
│   ├── model.joblib
│   └── metadata.json
├── src/
│   ├── config.py               # Caminhos, constantes e lista de atributos
│   ├── validation/schemas.py   # Contratos tabulares Pandera
│   ├── training/train.py       # Treinamento comparativo e tracking MLflow
│   └── api/
│       ├── schemas.py          # Contratos Pydantic v2 e validadores
│       ├── predictor.py        # Carregamento do modelo e inferência validada
│       └── main.py             # Endpoints FastAPI
└── tests/
    ├── test_validation.py      # Testes de contratos Pydantic e Pandera
    ├── test_training.py        # Testes de limpeza, treino e MLflow
    └── test_api.py             # Testes de integração da API FastAPI
```

---

## 👥 Autores

| Nome                                | Função no Projeto                               | GitHub                              |
| :---------------------------------- | :---------------------------------------------- | :---------------------------------- |
| **Mateus de Souza Nascimento**      | Analyst / DevOps / Data Scientist / ML Engineer | https://github.com/MateusSouza74    |
| **Raphael Dyorgenes Vitor**         | Analyst / DevOps / Data Scientist / ML Engineer | https://github.com/RaphaelDyorgenes |

## 📄 Licença

Este projeto está licenciado sob a **Licença MIT** — veja o arquivo [LICENSE](LICENSE) para detalhes.
