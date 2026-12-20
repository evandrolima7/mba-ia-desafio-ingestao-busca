import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from sqlalchemy.engine import Engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    database_url: str
    collection_name: str
    pdf_path: Path
    embedding_model: str
    embedding_dimensions: int
    chat_model: str


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("Preencha OPENAI_API_KEY no arquivo .env.")

    database_url = os.getenv(
        "DATABASE_URL", "postgresql+psycopg://postgres:postgres@127.0.0.1:5432/rag"
    )
    if not database_url.startswith("postgresql+psycopg://"):
        raise ValueError("Use uma DATABASE_URL iniciada com postgresql+psycopg://.")

    try:
        dimensions = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
    except ValueError as error:
        raise ValueError("OPENAI_EMBEDDING_DIMENSIONS deve ser um inteiro positivo.") from error
    if dimensions <= 0:
        raise ValueError("OPENAI_EMBEDDING_DIMENSIONS deve ser um inteiro positivo.")

    return Settings(
        database_url=database_url,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME", "documento"),
        pdf_path=PROJECT_ROOT / os.getenv("PDF_PATH", "document.pdf"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_dimensions=dimensions,
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna"),
    )


def create_vector_store(
    settings: Settings, engine: Engine, collection_name: str
) -> PGVector:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        chunk_size=64,
        request_timeout=30,
    )
    return PGVector(
        embeddings=embeddings,
        embedding_length=settings.embedding_dimensions,
        collection_name=collection_name,
        connection=engine,
        use_jsonb=True,
    )
