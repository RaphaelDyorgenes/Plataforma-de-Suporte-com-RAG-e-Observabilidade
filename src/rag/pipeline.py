"""Pipeline RAG com LangChain, leitura de PDF, chunking, FAISS, Guardrails e LLM."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import unicodedata

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    GEMINI_MODEL,
    LLM_PROVIDER,
    MANUAL_PDF_PATH,
    OPENAI_MODEL,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
)
from src.rag.guardrails import validate_guardrails
from src.rag.privacy import sanitize_pii

SYSTEM_PROMPT = (
    "Voce e um assistente de suporte bancario. Responda exclusivamente com base nos "
    "trechos do manual oficial fornecidos no contexto abaixo. Nao invente regras, valores "
    "ou procedimentos. Se a resposta nao constar no contexto, informe claramente que o "
    "manual oficial nao possui essa informacao e oriente o escalonamento ao suporte N2."
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


class LocalTfidfEmbeddings(Embeddings):
    """Embeddings locais deterministas baseados em TF-IDF para indexacao em FAISS."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            preprocessor=_strip_accents,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )
        self._fitted = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        matrix = self._vectorizer.fit_transform(texts)
        self._fitted = True
        return matrix.toarray().astype("float32").tolist()

    def embed_query(self, text: str) -> list[float]:
        if not self._fitted:
            raise RuntimeError("O indice de embeddings ainda nao foi ajustado aos documentos.")
        vector = self._vectorizer.transform([text])
        return vector.toarray()[0].astype("float32").tolist()


class RAGSupportService:
    """Servico de suporte generativo com leitura de PDF, chunking, FAISS, guardrails e LGPD."""

    def __init__(
        self,
        pdf_path: Path = MANUAL_PDF_PATH,
        chunk_size: int = RAG_CHUNK_SIZE,
        chunk_overlap: int = RAG_CHUNK_OVERLAP,
        llm_provider: str = LLM_PROVIDER,
    ) -> None:
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.llm_provider = llm_provider
        self.vector_store: FAISS | None = None
        self.chunks_count: int = 0

    @property
    def is_loaded(self) -> bool:
        """Retorna True quando o indice vetorial FAISS esta pronto para consulta."""
        return self.vector_store is not None

    def load(self) -> None:
        """Carrega o manual PDF, divide em chunks e indexa no banco vetorial FAISS em memoria."""
        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"Manual PDF nao encontrado em '{self.pdf_path}'. "
                "Execute 'python -m src.rag.build_manual_pdf' antes."
            )

        loader = PyPDFLoader(str(self.pdf_path))
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(pages)
        if not chunks:
            raise ValueError(f"Nenhum texto extraido do PDF '{self.pdf_path}'.")

        embeddings = LocalTfidfEmbeddings()
        self.vector_store = FAISS.from_documents(chunks, embeddings)
        self.chunks_count = len(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[Document, float]]:
        """Recupera os trechos mais relevantes do manual usando busca vetorial FAISS."""
        if not self.is_loaded or self.vector_store is None:
            raise RuntimeError("O pipeline RAG nao esta carregado em memoria.")
        return self.vector_store.similarity_search_with_score(query, k=top_k)

    def _resolve_provider(self) -> str:
        """Seleciona o provedor de LLM conforme configuracao e chaves disponiveis no ambiente."""
        provider = self.llm_provider
        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            return "openai"
        if provider == "gemini" and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            return "gemini"
        if provider == "auto":
            if os.getenv("OPENAI_API_KEY"):
                return "openai"
            if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                return "gemini"
        return "local_extractive"

    def _generate_with_llm(self, sanitized_question: str, context: str, provider: str) -> str:
        """Consulta o LLM externo (OpenAI ou Gemini) restringindo a resposta ao contexto do PDF."""
        user_prompt = (
            f"Contexto do manual oficial:\n{context}\n\n"
            f"Pergunta do usuario:\n{sanitized_question}\n\n"
            "Responda em portugues de forma objetiva usando apenas o contexto acima."
        )
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        if provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.0)
            response = llm.invoke(messages)
            return str(response.content).strip()

        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=api_key,
                temperature=0.0,
            )
            response = llm.invoke(messages)
            return str(response.content).strip()

        raise ValueError(f"Provedor LLM nao suportado: {provider}")

    @staticmethod
    def _build_local_extractive_answer(docs_with_scores: list[tuple[Document, float]]) -> str:
        """Gera resposta deterministica baseada exclusivamente nos trechos recuperados do PDF."""
        if not docs_with_scores:
            return (
                "Nao encontrei informacoes correspondentes no manual oficial. "
                "Encaminhe a solicitacao ao suporte especializado N2."
            )

        best_score = docs_with_scores[0][1]
        # Com vetores L2-normalizados, distancia L2 ao quadrado >= 1.98 indica sobreposicao quase nula
        if best_score >= 1.98:
            return (
                "O manual oficial nao contem informacoes suficientes para responder a essa duvida. "
                "Encaminhe o atendimento para a fila de suporte N2."
            )

        snippets: list[str] = []
        for doc, score in docs_with_scores:
            if score < 1.98:
                page = int(doc.metadata.get("page", 0)) + 1
                clean_text = " ".join(doc.page_content.split())
                snippets.append(f"[Pagina {page}] {clean_text}")

        return "Com base no manual oficial de suporte:\n" + "\n".join(snippets)

    def ask(self, question: str, top_k: int = 3) -> dict[str, Any]:
        """Executa o fluxo completo: guardrails -> sanitizacao LGPD -> busca FAISS -> resposta."""
        guardrail = validate_guardrails(question)
        if not guardrail.allowed:
            return {
                "answer": guardrail.reason or "Solicitacao bloqueada pelos guardrails de seguranca.",
                "blocked": True,
                "block_reason": guardrail.reason,
                "pii_redacted": False,
                "redacted_entities": [],
                "provider": "guardrail",
                "sources": [],
            }

        sanitization = sanitize_pii(question)
        docs_with_scores = self.retrieve(sanitization.sanitized_text, top_k=top_k)

        sources = [
            {
                "page": int(doc.metadata.get("page", 0)) + 1,
                "snippet": " ".join(doc.page_content.split())[:260],
            }
            for doc, score in docs_with_scores
            if score < 1.98
        ]

        context_text = "\n\n".join(
            f"(Pagina {int(doc.metadata.get('page', 0)) + 1}) {doc.page_content}"
            for doc, _ in docs_with_scores
        )

        provider = self._resolve_provider()
        if provider in {"openai", "gemini"}:
            answer = self._generate_with_llm(sanitization.sanitized_text, context_text, provider)
        else:
            answer = self._build_local_extractive_answer(docs_with_scores)

        return {
            "answer": answer,
            "blocked": False,
            "block_reason": None,
            "pii_redacted": sanitization.pii_redacted,
            "redacted_entities": sanitization.redacted_entities,
            "provider": provider,
            "sources": sources,
        }
