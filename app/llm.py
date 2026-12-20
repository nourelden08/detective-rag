"""Model and vector-store factories (the same building blocks as the LangChain lecture)."""
from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app import config


def get_llm(temperature: float = 0) -> ChatOllama:
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL,
                      temperature=temperature, num_ctx=4096)


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(collection_name=config.COLLECTION, embedding_function=get_embeddings(),
                  persist_directory=str(config.CHROMA_DIR))
