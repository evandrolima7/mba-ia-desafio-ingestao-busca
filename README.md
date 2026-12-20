# Ingestão e busca semântica com LangChain e PostgreSQL

Projeto do módulo Introdução ao LangChain do MBA Full Cycle. O script de ingestão extrai o texto do PDF, divide cada página em trechos de até 1.000 caracteres com sobreposição configurada de 150 caracteres e armazena os embeddings no PostgreSQL com pgVector.

A cada pergunta, o chat recupera até 10 trechos por similaridade e os envia à LLM no prompt do desafio. O chat pede à LLM uma evidência textual e verifica se ela aparece nos trechos recuperados. Quando a evidência falta, a resposta é `Não tenho informações necessárias para responder sua pergunta.`

## Pré-requisitos

- Python 3.11 ou superior.
- Docker em execução com Docker Compose v2.
- Uma chave de um projeto com acesso à [API da OpenAI](https://platform.openai.com/api-keys).

O projeto usa [text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small) com 1.536 dimensões para ingestão e consulta. As respostas usam o [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna). As chamadas consomem a cota da conta configurada.

## Como executar

Clone o fork e abra a pasta do projeto.

```sh
git clone https://github.com/evandrolima7/mba-ia-desafio-ingestao-busca.git
cd mba-ia-desafio-ingestao-busca
```

No Linux ou macOS, crie e ative o ambiente virtual e copie o arquivo de configuração.

```sh
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

No Windows, execute os equivalentes no PowerShell.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Preencha `OPENAI_API_KEY` no `.env`. O arquivo é ignorado pelo Git. Os demais valores do exemplo apontam para o `document.pdf` fornecido e para o PostgreSQL local na porta `5432`.

Execute na raiz do projeto, nesta ordem.

```sh
docker compose up -d
python src/ingest.py
python src/chat.py
```

Digite `sair` para encerrar o chat. Cada pergunta é avaliada de forma independente.

## Exemplo

```text
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

## Reingestão e troca de modelo

Para indexar outro PDF com texto selecionável, ajuste `PDF_PATH` no `.env` e execute `python src/ingest.py`. O caminho pode ser absoluto ou relativo à raiz do projeto. Uma ingestão concluída substitui o conteúdo da coleção configurada. Use outro `PG_VECTOR_COLLECTION_NAME` para manter uma coleção em separado.

Use o mesmo modelo e dimensão de embeddings na ingestão e no chat. Se mudar `OPENAI_EMBEDDING_MODEL` ou `OPENAI_EMBEDDING_DIMENSIONS`, refaça a ingestão. Quando a dimensão muda, recrie a tabela vetorial. Em um banco local descartável, `docker compose down -v` apaga todos os dados do volume deste projeto. Depois, suba o banco e execute a ingestão novamente. Para encerrar o banco preservando os dados, use `docker compose down`.

[Repositório de referência do desafio](https://github.com/devfullcycle/mba-ia-desafio-ingestao-busca)
