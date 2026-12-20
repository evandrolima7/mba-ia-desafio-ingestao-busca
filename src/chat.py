import sys

from openai import OpenAIError
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

from config import create_vector_store, load_settings
from search import build_search_chain


def main() -> int:
    try:
        settings = load_settings()
        engine = create_engine(
            settings.database_url,
            connect_args={"connect_timeout": 5},
            isolation_level="REPEATABLE READ",
        )
        try:
            store = create_vector_store(settings, engine, settings.collection_name)
            chain = build_search_chain(settings, store)

            print('Faça sua pergunta. Digite "sair" para encerrar.')
            while True:
                question = input("PERGUNTA: ").strip()
                if question.casefold() == "sair":
                    return 0
                if not question:
                    continue

                try:
                    print(f"RESPOSTA: {chain.invoke(question)}\n")
                except OpenAIError as error:
                    print(
                        f"Falha na API da OpenAI ({type(error).__name__}). "
                        "Confira a chave, os modelos e a cota.",
                        file=sys.stderr,
                    )
        finally:
            engine.dispose()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    except ValueError as error:
        print(f"Erro no chat: {error}", file=sys.stderr)
        return 1
    except SQLAlchemyError as error:
        print(
            f"Falha no PostgreSQL ({type(error).__name__}). "
            "Confira o Docker Compose, a DATABASE_URL e a ingestão.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
