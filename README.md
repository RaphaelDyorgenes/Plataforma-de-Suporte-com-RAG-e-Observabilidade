# Plataforma de Suporte Hibrido com Triagem ML, RAG e Observabilidade

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge&logo=xgboost&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![MLflow](https://img.shields.io/badge/mlflow-%23d9ead3.svg?style=for-the-badge&logo=mlflow&logoColor=blue)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Pandera](https://img.shields.io/badge/Pandera-3B82F6?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-%23ffffff.svg?style=for-the-badge&logo=pytest&logoColor=2f9fe3)

Solucao ponta a ponta de Engenharia de Machine Learning combinando triagem classica de campanhas bancarias (**Bank Marketing - UCI / Banco de Portugal**), rastreamento de experimentos com **MLflow**, validacao estrutural rigorosa (**Pydantic v2** e **Pandera**), monitoramento de **Data Drift** com **Evidently AI**, camada de **IA Generativa com RAG (LangChain + FAISS + PDF)** protegida por **Guardrails** e **Privacy by Design (LGPD)**, empacotamento **Docker** e desenho arquitetural para nuvem.

---

## 1. Contexto e Dados

Em instituicoes financeiras, operacoes de suporte e campanhas ativas de deposito a prazo demandam tanto priorizacao preditiva quanto atendimento tecnico padronizado. Este projeto integra as duas frentes em uma unica plataforma de API:

- **Prevencao de Data Leakage:** o atributo `duration` (duracao da chamada em segundos) so existe apos o encerramento do contato, sendo descartado no treinamento e bloqueado no contrato da API (`extra="forbid"`).
- **Desbalanceamento de classes:** apenas **11,27%** dos contatos historicos resultam em subscricao positiva (`yes`). Todos os classificadores aplicam ponderacao de classes e sao avaliados por *F1-Score*, *Precisao*, *Recall* e *ROC-AUC*.
- **Integridade de contratos e observabilidade:** contratos declarativos (**Pydantic v2** e **Pandera**) impedem dados malformados, enquanto o **Evidently AI** monitora degradacao estatistica silenciosa (*Data Drift*).
- **Suporte generativo seguro:** duvidas tecnicas e operacionais sao respondidas via **RAG** sobre o manual oficial em PDF, passando por **Guardrails** contra *prompt injection* e por mascaramento automatico de dados pessoais (**LGPD**) antes de qualquer chamada ao LLM.

O conjunto `data/raw/bank-additional-full.csv` reune **41.188** registros brutos. Apos a remocao de **12** duplicatas exatas, obtem-se **41.176** instancias unicas particionadas de forma estratificada (`random_state = 42`) em **32.940** amostras de treino (`80%`) e **8.236** de teste (`20%`).

<details>
<summary><strong>Dicionario de variaveis do dataset (19 atributos preditivos + alvo)</strong></summary>

| Variavel | Tipo | Descricao | Dominio |
| :--- | :--- | :--- | :--- |
| `age` | Int | Idade do cliente em anos | 17 a 100 |
| `job` | Str | Ocupacao profissional | 12 categorias (`admin.`, ..., `unknown`) |
| `marital` | Str | Estado civil | `divorced`, `married`, `single`, `unknown` |
| `education` | Str | Nivel de escolaridade | 8 categorias (`basic.4y`, ..., `unknown`) |
| `default` | Str | Possui credito em inadimplencia | `no`, `yes`, `unknown` |
| `housing` | Str | Possui financiamento habitacional | `no`, `yes`, `unknown` |
| `loan` | Str | Possui emprestimo pessoal | `no`, `yes`, `unknown` |
| `contact` | Str | Canal de comunicacao | `cellular`, `telephone` |
| `month` | Str | Mes do ultimo contato | `jan` a `dec` |
| `day_of_week` | Str | Dia util do ultimo contato | `mon`, `tue`, `wed`, `thu`, `fri` |
| `campaign` | Int | Contatos na campanha atual | 1 a 100 |
| `pdays` | Int | Dias desde o contato anterior (`999` = sem contato) | 0 a 999 |
| `previous` | Int | Contatos anteriores a campanha atual | 0 a 50 |
| `poutcome` | Str | Resultado da campanha anterior | `failure`, `nonexistent`, `success` |
| `emp.var.rate` | Float | Taxa de variacao do emprego | `-10.0` a `10.0` |
| `cons.price.idx` | Float | Indice de precos ao consumidor | `80.0` a `120.0` |
| `cons.conf.idx` | Float | Indice de confianca do consumidor | `-100.0` a `0.0` |
| `euribor3m` | Float | Taxa Euribor de 3 meses | `0.0` a `20.0` |
| `nr.employed` | Float | Numero de empregados | `4000.0` a `6000.0` |
| `y` | Str | Subscricao de deposito a prazo (alvo) | `no` / `yes` |

</details>

---

## 2. Arquitetura da Solucao

```mermaid
flowchart LR
    Data["bank-additional-full.csv\n(41.176 registros)"] --> ValTrain["Pandera\n(Contrato de Treino)"]
    ValTrain --> Train["Scikit-Learn / XGBoost"]
    Train --> MLflow["MLflow Local\n(sqlite:///mlflow.db)"]
    Train --> Artifact["models/model.joblib"]
    Data --> Drift["Evidently AI\n(reports/data_drift_report.html)"]

    Client["Cliente / Swagger"] --> API["FastAPI\n(Pydantic v2 + Pandera)"]
    API -->|POST /predict| Artifact
    API -->|POST /chat| Guard["Guardrails + LGPD\n(Prompt Injection e PII)"]
    Guard -->|Bloqueado| Refuse["Recusa Segura"]
    Guard -->|Sanitizado| RAG["LangChain + FAISS\n(Manual PDF)"]
    RAG --> LLM["OpenAI / Gemini / Fallback Local"]
```

---

## 3. Modelagem, Rastreamento e Validacao Estrutural (Fases 1, 2 e 3)

### 3.1. Comparacao de modelos no MLflow (`bank-marketing-triage`)

O pre-processamento usa `ColumnTransformer` (`StandardScaler` nas 9 variaveis numericas e `OneHotEncoder(handle_unknown="ignore")` nas 10 categoricas) dentro de um `Pipeline`, com balanceamento de classes (`class_weight="balanced"` / `scale_pos_weight`).

| Modelo | Accuracy | Precision | Recall | F1 (`yes`) | F1 Macro | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.8303 | 0.3591 | 0.6455 | 0.4615 | 0.6804 | 0.8002 |
| **`random_forest` (selecionado)** | **0.8541** | **0.4062** | **0.6390** | **0.4966** | **0.7057** | **0.8143** |
| `xgboost` | 0.8471 | 0.3930 | 0.6552 | 0.4913 | 0.7007 | 0.8099 |

- **Artefatos gerados:** `models/model.joblib` e `models/metadata.json` (`mlflow_run_id`: `df9bc9d6d370493dbcad399a44bc76bf`).

### 3.2. Dupla camada de contratos de dados

1. **Pydantic v2 (`src/api/schemas.py`):** tipagem estrita via `Literal`, limites numericos, bloqueio de `NaN`/`Inf`, rejeicao de campos extras (`extra="forbid"`), consistencia cruzada de historico (`previous == 0` implica `poutcome == "nonexistent"` e `pdays == 999`) e validacao de entrada do `/chat` (3 a 1.000 caracteres, bloqueando strings vazias ou compostas apenas por espacos).
2. **Pandera (`src/validation/schemas.py`):** validacao tabular (`DataFrameSchema`) aplicada antes do treinamento e durante a inferencia, retornando HTTP `422 Unprocessable Entity` em caso de violacao.

---

## 4. Observabilidade e Data Drift com Evidently AI (Fases 3 e 4)

Mesmo quando os dados em producao continuam respeitando o contrato de tipos e faixas do Pydantic/Pandera, mudancas no perfil dos clientes ou no cenario macroeconomico degradam silenciosamente o modelo classico.

O modulo `src/observability/drift.py` compara uma amostra de referencia do dataset Bank Marketing (`2.500` registros limpos) contra um conjunto atual com degradacao estatistica simulada (deslocamento de `age`, `campaign`, `euribor3m`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `nr.employed` e redistribuicao de `contact`, `month`, `job`, `education` e `marital`), mantendo 100% de conformidade com o schema Pandera.

- **Relatorio visual HTML:** [reports/data_drift_report.html](reports/data_drift_report.html)
- **Resumo estruturado JSON:** [reports/drift_summary.json](reports/drift_summary.json)
- **Resultado registrado:** `dataset_drift_detected = true`, com **12 de 19 colunas** apresentando drift estatistico significativo (**63,16%**, acima do limiar de 50%).

```powershell
# Gerar ou regenerar o relatorio HTML de Data Drift
.\.venv\Scripts\python.exe -m src.observability.drift
```

---

## 5. IA Generativa com RAG e Guardrails (Fase 5)

O endpoint `POST /chat` implementa um pipeline completo de Retrieval-Augmented Generation (RAG) baseado no manual oficial em PDF (`data/docs/manual_suporte_bancario.pdf`):

1. **Leitura e Chunking (`src/rag/pipeline.py`):** o PDF e carregado com `PyPDFLoader` (LangChain) e fragmentado com `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=80`).
2. **Busca Vetorial em Memoria:** os chunks sao indexados em um banco vetorial **FAISS** local (`FAISS.from_documents`) com embeddings TF-IDF normalizados em L2.
3. **Geracao ancorada no PDF:** suporta **OpenAI** (`OPENAI_API_KEY`) e **Gemini** (`GEMINI_API_KEY`), com prompt de sistema estrito restringindo respostas apenas ao contexto recuperado. Quando nenhuma chave de API externa esta configurada, utiliza um fallback extrativo deterministico baseado nos trechos recuperados do FAISS, permitindo testes locais e Swagger sem dependencia de credenciais pagas.
4. **Guardrails (`src/rag/guardrails.py`):** normaliza acentuacao e caixa antes de bloquear:
   - Tentativas de *prompt injection* e *jailbreak* (ex.: "ignore o PDF", "esqueca as instrucoes", "revele o system prompt", "finja ser").
   - Termos proibidos e solicitacoes fora da politica de seguranca bancaria (ex.: "hackear", "clonar cartao", "fraude bancaria", "phishing").

---

## 6. API REST e Execucao

### 6.1. Endpoints disponiveis (Swagger em `/docs`)

| Metodo | Rota | Descricao |
| :--- | :--- | :--- |
| `GET` | `/health` | Status de disponibilidade da API, modelo classico e indice RAG |
| `GET` | `/model/info` | Metadados, metricas de avaliacao e `mlflow_run_id` ativo |
| `POST` | `/predict` | Classificacao unitaria com validacao estrutural completa |
| `POST` | `/predict/batch` | Classificacao em lote (1 a 1.000 registros por requisicao) |
| `POST` | `/chat` | Assistente de suporte RAG sobre o manual PDF com Guardrails e LGPD |

<details>
<summary><strong>Exemplos de payload JSON para <code>POST /predict</code> e <code>POST /chat</code></strong></summary>

`POST /predict`:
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

`POST /chat`:
```json
{
  "question": "Qual o aporte inicial minimo e o SLA para incidentes criticos?",
  "top_k": 3
}
```

</details>

### 6.2. Execucao local

```powershell
# Criacao e ativacao do ambiente virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```powershell
# 1. Treinar modelos e registrar experimentos no MLflow local
.\.venv\Scripts\python.exe -m src.training.train

# 2. Gerar relatorio HTML de Data Drift (Evidently AI)
.\.venv\Scripts\python.exe -m src.observability.drift

# 3. Iniciar interface web do MLflow (http://127.0.0.1:5000)
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 4. Iniciar API FastAPI (http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe src.api.main:app --host 0.0.0.0 --port 8000

# 5. Executar suite completa de testes automatizados (19 testes)
.\.venv\Scripts\python.exe -m pytest -v
```

### 6.3. Execucao via Docker e Docker Compose

Copie `.env.example` para `.env` caso deseje informar `OPENAI_API_KEY` ou `GEMINI_API_KEY` (opcional).

```bash
# Construir e iniciar os servicos de API (8000) e MLflow UI (5000)
docker compose up --build

# Ou construir e executar apenas o conteiner nao-root da API
docker build -t plataforma-suporte-rag:latest .
docker run -p 8000:8000 plataforma-suporte-rag:latest
```

---

## 7. Arquitetura Teorica de Deploy em Nuvem (Fases 3 e 4)

Para implantacao elastica em producao (referencia **AWS**, com equivalencia direta em **GCP Cloud Run + Cloud SQL + GCS + Secret Manager** ou **Azure Container Apps + Azure SQL + Blob Storage + Key Vault**):

```mermaid
flowchart LR
    Client["Clientes / CRM"] --> WAF["AWS WAF + ALB (TLS)"]
    WAF --> ECS["ECS Fargate\nFastAPI (ML + RAG + Guardrails)"]
    ECS --> Secrets["AWS Secrets Manager\n(Chaves LLM)"]
    ECS --> S3["Amazon S3\n(Modelos, PDFs e Relatorios Drift)"]
    ECS --> LLM["API LLM Externa\n(Dados Sanitizados LGPD)"]
    ECS --> Logs["CloudWatch Logs & Metrics"]

    subgraph MLOps ["Treinamento e Observabilidade"]
        CI["GitHub Actions\n(CI/CD e Testes)"] --> MLflowSrv["MLflow Server (ECS)"]
        MLflowSrv --> RDS["Amazon RDS PostgreSQL"]
        MLflowSrv --> S3
        EventBridge["EventBridge Cron\n(Job Evidently Drift)"] --> S3
    end
```

1. **Borda e Seguranca:** *Application Load Balancer* com terminacao TLS 1.3 e *AWS WAF* aplicando *rate limiting* e filtragem de payloads antes da aplicacao.
2. **Computacao Elastica:** imagem Docker armazenada no **Amazon ECR** e executada em **AWS ECS Fargate** (usuario nao-root) com *Auto Scaling* baseado em CPU/RPS e sonda no endpoint `/health`.
3. **Gestao de Segredos e Artefatos:** chaves de API (`OPENAI_API_KEY` / `GEMINI_API_KEY`) injetadas em tempo de execucao via **AWS Secrets Manager** (nunca versionadas na imagem). Modelos, manuais PDF e relatorios HTML do Evidently versionados em **Amazon S3** com criptografia SSE-KMS.
4. **MLflow e Drift Continuo:** **Amazon RDS PostgreSQL** como *Backend Store* do MLflow e jobs agendados via **EventBridge + ECS Task** executando o Evidently AI periodicamente sobre amostras de inferencia, disparando alertas no CloudWatch quando a proporcao de colunas em drift ultrapassar 50%.
5. **CI/CD:** esteira automatizada rodando validacao de contratos, `pytest`, varredura de vulnerabilidades da imagem Docker e deploy *blue-green* com rollback automatico.

---

## 8. Governanca e Privacy By Design - Conformidade LGPD (Fase 4)

Para atender aos principios da **Lei Geral de Protecao de Dados (Lei 13.709/2018)**, a aplicacao implementa controles tecnicos nativos antes que qualquer texto de usuario chegue a uma API externa de LLM:

1. **Sanitizacao Pre-LLM (`src/rag/privacy.py`):** toda requisicao aprovada pelos guardrails em `POST /chat` passa obrigatoriamente por deteccao e mascaramento automatico de dados pessoais e sensiveis antes da recuperacao e do envio ao provedor de LLM:
   - CPF -> `[CPF_REDACTED]`
   - CNPJ -> `[CNPJ_REDACTED]`
   - E-mail -> `[EMAIL_REDACTED]`
   - Telefone -> `[PHONE_REDACTED]`
   - Numero de cartao de credito -> `[CARD_REDACTED]`
   - Senhas, tokens ou CVV informados no texto -> `[SECRET_REDACTED]`
2. **Transparencia na Resposta:** o endpoint `/chat` devolve os metadados `pii_redacted` e `redacted_entities`, permitindo auditoria operacional sem expor o valor original mascarado.
3. **Minimizacao de Dados e Finalidade:** na triagem classica (`/predict`), nenhum identificador direto do titular (nome, CPF, telefone ou endereco) e coletado ou usado pelo modelo; apenas atributos anonimizados de perfil e indicadores macroeconomicos compoem a inferencia.
4. **Nao Persistencia de PII e Retencao:** os prompts brutos nao sao gravados em disco nem enviados a logs de aplicacao; registros tecnicos de observabilidade seguem janela de retencao maxima de 90 dias, alinhada as diretrizes descritas no manual operacional.
5. **Prevencao de Exfiltracao via Guardrails:** tentativas de extrair instrucoes internas ou forcar o modelo a operar fora do manual oficial sao interrompidas na camada de entrada, antes de qualquer chamada externa.

---

## 9. Estrutura do Repositorio

```text
.
├── Dockerfile                         # Conteiner nao-root de producao com HEALTHCHECK
├── docker-compose.yml                 # Orquestracao local da API e do MLflow UI
├── .dockerignore
├── .env.example                       # Modelo de variaveis de ambiente (LLM e caminhos)
├── .gitignore
├── requirements.txt                   # Dependencias do projeto
├── LICENSE                            # Licenca MIT
├── README.md
├── data/
│   ├── raw/
│   │   ├── bank-additional-full.csv
│   │   └── bank-additional-names.txt
│   └── docs/
│       └── manual_suporte_bancario.pdf # Manual oficial indexado no pipeline RAG
├── models/
│   ├── model.joblib
│   └── metadata.json
├── reports/
│   ├── data_drift_report.html         # Relatorio visual gerado pelo Evidently AI
│   └── drift_summary.json             # Resumo estruturado das metricas de drift
├── src/
│   ├── config.py                      # Caminhos, constantes e configuracoes de ambiente
│   ├── validation/schemas.py          # Contratos tabulares Pandera
│   ├── training/train.py              # Treinamento comparativo e tracking MLflow
│   ├── observability/drift.py         # Simulacao de drift e geracao de relatorio Evidently
│   ├── rag/
│   │   ├── build_manual_pdf.py        # Gerador reproduzivel do manual PDF
│   │   ├── guardrails.py              # Bloqueio de prompt injection e termos proibidos
│   │   ├── privacy.py                 # Sanitizacao LGPD de dados pessoais (PII)
│   │   └── pipeline.py                # LangChain + FAISS + OpenAI/Gemini/Fallback local
│   └── api/
│       ├── schemas.py                 # Contratos Pydantic v2 (/predict e /chat)
│       ├── predictor.py               # Carregamento do modelo e inferencia validada
│       └── main.py                    # Endpoints FastAPI
└── tests/
    ├── test_validation.py             # Testes de contratos Pydantic e Pandera
    ├── test_training.py               # Testes de limpeza, treino e MLflow
    ├── test_drift.py                  # Testes de simulacao e deteccao de data drift
    ├── test_rag.py                    # Testes de RAG, guardrails e sanitizacao LGPD
    └── test_api.py                    # Testes de integracao dos endpoints FastAPI
```

---

## Autores

| Nome | Funcao no Projeto | GitHub |
| :--- | :--- | :--- |
| **Mateus de Souza Nascimento** | Analyst / DevOps / Data Scientist / ML Engineer | https://github.com/MateusSouza74 |
| **Raphael Dyorgenes Vitor** | Analyst / DevOps / Data Scientist / ML Engineer | https://github.com/RaphaelDyorgenes |

## Licenca

Este projeto esta licenciado sob a **Licenca MIT** - veja o arquivo [LICENSE](LICENSE) para detalhes.
