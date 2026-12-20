import sys
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAIError
from pypdf.errors import PyPdfError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from config import Settings, create_vector_store, load_settings


def load_chunks(settings: Settings) -> list[Document]:
    if not settings.pdf_path.is_file():
        raise ValueError(f"PDF não encontrado em {settings.pdf_path}.")

    pages = PyPDFLoader(str(settings.pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("O PDF não contém texto extraível. Digitalizações exigem OCR prévio.")

    for chunk in chunks:
        chunk.metadata["source"] = settings.pdf_path.name
        chunk.metadata["embedding_model"] = settings.embedding_model
    return chunks


def ingest_pdf(settings: Settings) -> int:
    chunks = load_chunks(settings)
    engine = create_engine(settings.database_url, connect_args={"connect_timeout": 5})
    staging_name = f"ingestao_{uuid4().hex}"
    try:
        store = create_vector_store(settings, engine, staging_name)
        try:
            store.add_documents(chunks)
            # O chat só passa a ver o novo PDF depois que a troca for confirmada.
            params = {"name": settings.collection_name, "staging": staging_name}
            with engine.begin() as connection:
                connection.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:name))"), params
                )
                connection.execute(
                    text("DELETE FROM langchain_pg_collection WHERE name = :name"),
                    params,
                )
                connection.execute(
                    text(
                        "UPDATE langchain_pg_collection SET name = :name "
                        "WHERE name = :staging"
                    ),
                    params,
                )
        except (Exception, KeyboardInterrupt):
            try:
                store.delete_collection()
            except SQLAlchemyError:
                print("Não foi possível remover a coleção temporária.", file=sys.stderr)
            raise
    finally:
        engine.dispose()
    return len(chunks)


def main() -> int:
    try:
        settings = load_settings()
        count = ingest_pdf(settings)
    except ValueError as error:
        print(f"Erro na ingestão: {error}", file=sys.stderr)
        return 1
    except (OSError, PyPdfError):
        print("Não foi possível ler o PDF. Confira o caminho e o arquivo.", file=sys.stderr)
        return 1
    except OpenAIError as error:
        print(
            f"Falha ao gerar embeddings ({type(error).__name__}). "
            "Confira a chave, o modelo e a cota da API da OpenAI.",
            file=sys.stderr,
        )
        return 1
    except SQLAlchemyError as error:
        print(
            f"Falha no PostgreSQL ({type(error).__name__}). "
            "Confira o Docker Compose, a DATABASE_URL e a dimensão da tabela vetorial.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("\nIngestão interrompida.", file=sys.stderr)
        return 130

    print(f"{count} trechos de {settings.pdf_path.name} gravados em '{settings.collection_name}'.")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
