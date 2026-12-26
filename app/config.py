"""Environment configuration. Never commit a real .env file."""
from dataclasses import dataclass
import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://docquery:docquery@localhost:5432/docquery"
    model_provider: str = "gemini"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    generation_model: str = "gemini-3.5-flash-lite"
    embedding_dimensions: int = 3072
    max_pdf_mb: int = 10
    max_pages: int = 30
    max_chunks: int = 150
    chunk_chars: int = 950
    overlap_sentences: int = 1
    self_rag: bool = False
    self_rag_max_retries: int = 2


@lru_cache

def get_settings() -> Settings:
    provider = os.getenv("MODEL_PROVIDER", Settings.model_provider).strip().lower()
    dimensions = int(os.getenv("OLLAMA_EMBEDDING_DIMENSIONS", "768")) if provider == "ollama" else 3072
    return Settings(
        model_provider=provider,
        ollama_url=os.getenv("OLLAMA_URL", Settings.ollama_url).strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", Settings.ollama_model).strip(),
        ollama_embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", Settings.ollama_embedding_model).strip(),
        embedding_dimensions=dimensions,
        self_rag_max_retries=max(0, int(os.getenv("SELF_RAG_MAX_RETRIES", "2"))),
        database_url=os.getenv("DATABASE_URL", Settings.database_url),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", Settings.embedding_model),
        generation_model=os.getenv("GENERATION_MODEL", Settings.generation_model),
        self_rag=os.getenv("SELF_RAG", "false").strip().lower() in {"1", "true", "yes", "on"},
    )
