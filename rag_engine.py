"""
RAG Engine Module
Coordinates document retrieval, prompt synthesis, and grounded generation with citation tracking.
"""

from typing import List, Dict, Any, Generator, Optional, Tuple
from vector_store import LocalVectorStore
from ollama_client import OllamaClient

SYSTEM_PROMPT_RAG = """You are an expert Document Intelligence Assistant running locally on the user's private machine.
Your task is to answer the user's question accurately based ONLY on the provided context retrieved from their local documents (PDFs, Word documents, PowerPoint presentations, and notes).

Strict Guidelines:
1. Always base your response directly on the provided context passages. Do not hallucinate or invent facts not present in the documents.
2. Whenever citing information, always refer specifically to the document name and location (e.g., "[Report.pdf, Page 3]" or "[Strategy.pptx, Slide 8]").
3. If the context does not contain enough information to answer the question, clearly state: "Based on the provided documents, I could not find information regarding..."
4. Format your output cleanly with markdown headings, structured bullet points, and bold text for key terms.
5. Provide concise, direct, professional answers.
"""

SYSTEM_PROMPT_SUMMARY = """You are an expert Document Intelligence Assistant.
Provide a clear, well-structured executive summary of the provided document content.
Include:
- 📌 Overview / Purpose
- 🔑 Key Findings & Core Topics (organized by slide or section if applicable)
- 📊 Important Metrics, Data Points, or Decisions
- ⚡ Action Items / Next Steps (if any)
Format using clean Markdown with bullet points.
"""

class RAGEngine:
    def __init__(
        self,
        vector_store: LocalVectorStore,
        ollama_client: OllamaClient,
        default_model: str = "phi3"
    ):
        self.vector_store = vector_store
        self.ollama = ollama_client
        self.default_model = default_model

    def build_context_prompt(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks with citations into context for LLM."""
        context_parts = []
        for i, c in enumerate(context_chunks):
            source = c.get("source", "Unknown")
            location = c.get("location", "")
            loc_str = f" ({location})" if location else ""
            score = c.get("score", 0)
            text = c.get("text", "").strip()
            context_parts.append(f"--- Context Source [{i+1}]: {source}{loc_str} (Match: {score}%) ---\n{text}")

        joined_context = "\n\n".join(context_parts)
        prompt = f"""Context from uploaded documents:
{joined_context}

---
User Question: {query}

Please answer the question accurately using the context above. Include citations [Source, Location] for key statements."""
        return prompt

    def query_stream(
        self,
        query: str,
        model: Optional[str] = None,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> Tuple[Generator[str, None, None], List[Dict[str, Any]]]:
        """
        Executes RAG search, formats context, and returns (token_stream_generator, citations_list).
        """
        active_model = model or self.default_model

        # 1. Retrieve relevant context chunks
        matched_chunks = self.vector_store.search(
            query=query,
            n_results=top_k,
            source_filter=source_filter
        )

        if not matched_chunks:
            def empty_gen():
                yield "I don't have any indexed documents to search from yet. Please upload a PDF, Word (.docx), or PowerPoint (.pptx) file in the sidebar to get started!"
            return empty_gen(), []

        # 2. Build augmented prompt
        augmented_user_message = self.build_context_prompt(query, matched_chunks)

        # 3. Prepare messages for Ollama chat
        messages = []
        if chat_history:
            # Include recent turns for conversational context
            for msg in chat_history[-4:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
        
        # Replace the final user message with the RAG-augmented prompt
        messages.append({"role": "user", "content": augmented_user_message})

        # 4. Stream response
        token_stream = self.ollama.stream_chat(
            model=active_model,
            messages=messages,
            system=SYSTEM_PROMPT_RAG,
            temperature=0.2
        )

        return token_stream, matched_chunks

    def summarize_document(
        self,
        source_name: str,
        model: Optional[str] = None
    ) -> Generator[str, None, None]:
        """Generates an executive summary for an entire uploaded document."""
        active_model = model or self.default_model

        # Fetch all chunks for this document
        chunks = self.vector_store.search(
            query="overview summary main points key topics conclusion",
            n_results=10,
            source_filter=source_name
        )

        if not chunks:
            yield f"No content found for document '{source_name}'."
            return

        combined_text = "\n\n".join([f"[{c.get('location', '')}]\n{c.get('text', '')}" for c in chunks])
        prompt = f"Please summarize this document: '{source_name}'.\n\nContent:\n{combined_text}"

        messages = [{"role": "user", "content": prompt}]
        for token in self.ollama.stream_chat(
            model=active_model,
            messages=messages,
            system=SYSTEM_PROMPT_SUMMARY,
            temperature=0.2
        ):
            yield token
