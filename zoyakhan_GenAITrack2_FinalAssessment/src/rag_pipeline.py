import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "clinical_docs.json"


class LocalHashEmbeddings(Embeddings):
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vectorize(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for token in text.lower().split():
            idx = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % self.dim
            vector[idx] += 1.0
        norm = sum(v * v for v in vector) ** 0.5
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vectorize(text)


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    source_id: str
    title: str
    specialty: str
    text: str


def load_clinical_docs(path: Path) -> List[Document]:
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    docs: List[Document] = []
    for row in records:
        docs.append(
            Document(
                page_content=row["text"],
                metadata={
                    "source_id": row["source_id"],
                    "title": row["title"],
                    "specialty": row["specialty"],
                },
            )
        )
    return docs


def choose_embeddings() -> Embeddings:
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbeddings(model="text-embedding-3-small")
    return LocalHashEmbeddings(dim=512)


def build_vectorstore(docs: Optional[List[Document]] = None) -> FAISS:
    source_docs = docs or load_clinical_docs(DATA_PATH)
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50)
    chunks = splitter.split_documents(source_docs)
    embeddings = choose_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def retrieve_with_scores(vectorstore: FAISS, query: str, k: int = 4) -> List[RetrievedChunk]:
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)
    chunks: List[RetrievedChunk] = []
    for i, (doc, score) in enumerate(docs_with_scores, start=1):
        chunks.append(
            RetrievedChunk(
                rank=i,
                score=float(score),
                source_id=doc.metadata.get("source_id", "UNKNOWN"),
                title=doc.metadata.get("title", "Untitled"),
                specialty=doc.metadata.get("specialty", "general"),
                text=doc.page_content.strip().replace("\n", " "),
            )
        )
    return chunks


def build_generation_prompt(specialty: str, evidence: str) -> PromptTemplate:
    return PromptTemplate.from_template(
        """You are an evidence-grounded clinical assistant.
Specialty: {specialty}
Evidence preference: {evidence}

Use only the retrieved context. If insufficient, say what is missing.
Cite source IDs inline in square brackets.
Do not provide definitive diagnosis.

Retrieved context:
{context}

Question:
{question}
"""
    ).partial(specialty=specialty, evidence=evidence)


def format_retrieval_only_answer(query: str, chunks: List[RetrievedChunk]) -> str:
    lines = [f"Query: {query}", "", "Grounded retrieval summary:"]
    for chunk in chunks:
        lines.append(
            f"{chunk.rank}. [{chunk.source_id}] {chunk.title} | specialty={chunk.specialty} | score={chunk.score:.4f}: {chunk.text}"
        )
    lines.append("")
    lines.append("Clinical note: Final decisions require licensed clinician judgment.")
    return "\n".join(lines)


def generate_llm_answer(
    llm: ChatOpenAI,
    prompt: PromptTemplate,
    chunks: List[RetrievedChunk],
    query: str,
) -> str:
    context_text = "\n".join([f"[{c.source_id}] {c.title}: {c.text}" for c in chunks])
    prompt_input = prompt.format(context=context_text, question=query)
    response = llm.invoke(prompt_input)
    return str(response.content)


def answer_query(
    vectorstore: FAISS,
    query: str,
    specialty: str = "general",
    evidence: str = "summary",
    answer_mode: str = "retrieve",
    k: int = 4,
) -> tuple[str, List[RetrievedChunk]]:
    chunks = retrieve_with_scores(vectorstore, query, k=k)
    if answer_mode == "generate" and os.getenv("OPENAI_API_KEY"):
        prompt = build_generation_prompt(specialty, evidence)
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        return generate_llm_answer(llm, prompt, chunks, query), chunks
    return format_retrieval_only_answer(query, chunks), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical RAG assistant with FAISS + LangChain")
    parser.add_argument("--query", required=True, help="Clinical question")
    parser.add_argument("--specialty", default="general", help="Medical specialty context")
    parser.add_argument(
        "--evidence",
        default="summary",
        choices=["summary", "guidelines", "citations"],
        help="Preferred evidence style",
    )
    parser.add_argument(
        "--answer-mode",
        default="retrieve",
        choices=["retrieve", "generate"],
        help="retrieve: show grounded snippets | generate: LLM synthesis",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of retrieved chunks")
    args = parser.parse_args()

    vectorstore = build_vectorstore()
    answer, chunks = answer_query(
        vectorstore=vectorstore,
        query=args.query,
        specialty=args.specialty,
        evidence=args.evidence,
        answer_mode=args.answer_mode,
        k=args.top_k,
    )

    print(answer)
    if args.answer_mode == "generate" and os.getenv("OPENAI_API_KEY"):
        print("\nTop retrieved evidence:")
        for c in chunks:
            print(f"- rank={c.rank} [{c.source_id}] {c.title} | score={c.score:.4f}")


if __name__ == "__main__":
    main()
