"""
Vector Store Module
Manages local SQLite vector embeddings, persistence, document registry, and edit history.
Runs 100% offline with zero heavy external dependencies.
"""

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from document_parser import DocumentChunk, parse_file
from myai_native_client import DEFAULT_NATIVE_MODEL, NATIVE_MLX_URL, NativeMLXClient
from ollama_client import DEFAULT_BASE_URL, OllamaClient

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Computes cosine similarity between two float vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(v1, v2):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class SQLiteVectorStore:
    """
    Lightweight, embedded vector store + document & edit registry using SQLite
    and local neural embeddings (MY AI Native MLX by default).
    """

    def __init__(
        self,
        db_path: str = "./chroma_db/vectors.db",
        ollama_base_url: str = DEFAULT_BASE_URL,
        llm_client: Optional[Any] = None,
    ):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        if llm_client is not None:
            self.ollama = llm_client
            self.embed_model = DEFAULT_NATIVE_MODEL if isinstance(llm_client, NativeMLXClient) else "nomic-embed-text"
        elif ollama_base_url == DEFAULT_BASE_URL:
            self.ollama = NativeMLXClient(base_url=NATIVE_MLX_URL)
            self.embed_model = DEFAULT_NATIVE_MODEL
        else:
            self.ollama = OllamaClient(base_url=ollama_base_url)
            self.embed_model = "nomic-embed-text"
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT,
                    file_type TEXT,
                    location TEXT,
                    text TEXT,
                    metadata_json TEXT,
                    embedding_json TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_source ON document_chunks(source)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    file_path TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    last_modified REAL,
                    chunk_count INTEGER DEFAULT 0,
                    total_pages_or_slides TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS edit_history (
                    id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    source TEXT NOT NULL,
                    backup_path TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    diff_preview TEXT,
                    created_at TEXT NOT NULL,
                    undone INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trained_skills (
                    id TEXT PRIMARY KEY,
                    trigger_phrase TEXT NOT NULL,
                    category TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    embedding_json TEXT DEFAULT '[]',
                    source TEXT DEFAULT 'seed',
                    use_count INTEGER DEFAULT 0,
                    success_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS personal_memory (
                    id TEXT PRIMARY KEY,
                    key TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS todos (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    done INTEGER DEFAULT 0,
                    due TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
            """)

    def _get_embedding(self, text: str) -> List[float]:
        """Fetch embedding from local Ollama nomic-embed-text."""
        emb = self.ollama.generate_embedding(text, model=self.embed_model)
        return emb or []

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0

        rows = []
        for i, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "doc")
            chunk_idx = chunk.metadata.get("chunk_index", i)
            page_or_slide = chunk.metadata.get("page") or chunk.metadata.get("slide") or 0
            raw_hash = hashlib.md5(
                f"{source}_{page_or_slide}_{chunk_idx}_{chunk.text[:50]}".encode()
            ).hexdigest()[:10]
            doc_id = f"{source}_{page_or_slide}_{chunk_idx}_{raw_hash}"

            emb = self._get_embedding(chunk.text)

            rows.append((
                doc_id,
                source,
                chunk.metadata.get("file_type", ""),
                chunk.metadata.get("location", ""),
                chunk.text,
                json.dumps(chunk.metadata),
                json.dumps(emb),
            ))

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO document_chunks
                (id, source, file_type, location, text, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return len(chunks)

    def index_file(self, file_path: str) -> Dict[str, Any]:
        """Parses a local file on disk, replaces its chunks, and registers its real disk path."""
        abs_path = os.path.abspath(file_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"File not found: {abs_path}")

        filename = os.path.basename(abs_path)
        chunks = parse_file(abs_path, filename, file_path=abs_path)

        # Remove previous chunks for this file_path or source
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM document_chunks WHERE source = ?", (filename,))

        chunk_count = self.add_chunks(chunks) if chunks else 0

        ext = os.path.splitext(filename)[1].lower().lstrip(".")
        file_type = chunks[0].metadata.get("file_type", ext) if chunks else ext
        total = "N/A"
        if chunks:
            meta0 = chunks[0].metadata
            total = str(meta0.get("total_pages") or meta0.get("total_slides") or "N/A")

        now_iso = datetime.now().isoformat(timespec="seconds")
        mtime = os.path.getmtime(abs_path)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO documents (file_path, source, file_type, added_at, last_modified, chunk_count, total_pages_or_slides)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    source = excluded.source,
                    file_type = excluded.file_type,
                    last_modified = excluded.last_modified,
                    chunk_count = excluded.chunk_count,
                    total_pages_or_slides = excluded.total_pages_or_slides
                """,
                (abs_path, filename, file_type, now_iso, mtime, chunk_count, total),
            )

        return {
            "file_path": abs_path,
            "source": filename,
            "file_type": file_type,
            "chunks": chunk_count,
            "total_pages_or_slides": total,
            "exists": True,
            "added_at": now_iso,
        }

    def _backfill_legacy_documents(self) -> None:
        """Registers any legacy chunks whose matching files exist in the workspace directory."""
        with sqlite3.connect(self.db_path) as conn:
            existing_sources = {
                row[0] for row in conn.execute("SELECT source FROM documents").fetchall()
            }
            chunk_rows = conn.execute(
                "SELECT source, file_type, COUNT(*), metadata_json FROM document_chunks GROUP BY source"
            ).fetchall()

            for source, file_type, chunk_count, meta_str in chunk_rows:
                if source in existing_sources:
                    continue
                meta = json.loads(meta_str) if meta_str else {}
                candidate = meta.get("file_path")
                if not candidate or not os.path.isfile(candidate):
                    ws_candidate = os.path.join(WORKSPACE_DIR, source)
                    if os.path.isfile(ws_candidate):
                        candidate = ws_candidate
                    else:
                        continue
                abs_path = os.path.abspath(candidate)
                total = str(meta.get("total_pages") or meta.get("total_slides") or "N/A")
                now_iso = datetime.now().isoformat(timespec="seconds")
                mtime = os.path.getmtime(abs_path)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO documents
                    (file_path, source, file_type, added_at, last_modified, chunk_count, total_pages_or_slides)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (abs_path, source, file_type or "", now_iso, mtime, chunk_count, total),
                )

    def get_documents(self) -> List[Dict[str, Any]]:
        """Returns registered documents with real disk paths and live existence flags."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT file_path, source, file_type, added_at, last_modified, chunk_count, total_pages_or_slides
                FROM documents
                ORDER BY added_at DESC, source ASC
                """
            ).fetchall()

        result = []
        for file_path, source, file_type, added_at, last_modified, chunk_count, total in rows:
            result.append({
                "file_path": file_path,
                "source": source,
                "file_type": file_type,
                "added_at": added_at,
                "last_modified": last_modified,
                "chunks": chunk_count,
                "total_pages_or_slides": total or "N/A",
                "exists": os.path.isfile(file_path),
            })
        return result

    def delete_document(self, file_path_or_source: str) -> None:
        """Removes a document from the DocAI index (does NOT delete the user's file on disk)."""
        target_abs = os.path.abspath(file_path_or_source)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT file_path, source FROM documents WHERE file_path = ? OR source = ?",
                (target_abs, file_path_or_source),
            ).fetchone()
            if row:
                fp, src = row
                conn.execute("DELETE FROM documents WHERE file_path = ?", (fp,))
                conn.execute("DELETE FROM document_chunks WHERE source = ?", (src,))
            else:
                conn.execute(
                    "DELETE FROM document_chunks WHERE source = ?",
                    (file_path_or_source,),
                )

    def record_edit(
        self,
        edit_id: str,
        file_path: str,
        source: str,
        backup_path: str,
        operation: str,
        summary: str,
        diff_preview: str = "",
    ) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO edit_history
                (id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (edit_id, os.path.abspath(file_path), source, backup_path, operation, summary, diff_preview, now_iso),
            )

    def get_edit_history(self, file_path: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            if file_path:
                rows = conn.execute(
                    """
                    SELECT id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone
                    FROM edit_history
                    WHERE file_path = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (os.path.abspath(file_path), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone
                    FROM edit_history
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [
            {
                "id": r[0],
                "file_path": r[1],
                "source": r[2],
                "backup_path": r[3],
                "operation": r[4],
                "summary": r[5],
                "diff_preview": r[6] or "",
                "created_at": r[7],
                "undone": bool(r[8]),
            }
            for r in rows
        ]

    def get_undoable_edit(
        self,
        edit_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            if edit_id:
                row = conn.execute(
                    """
                    SELECT id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone
                    FROM edit_history
                    WHERE id = ? AND undone = 0
                    """,
                    (edit_id,),
                ).fetchone()
            elif file_path:
                row = conn.execute(
                    """
                    SELECT id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone
                    FROM edit_history
                    WHERE file_path = ? AND undone = 0
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (os.path.abspath(file_path),),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, file_path, source, backup_path, operation, summary, diff_preview, created_at, undone
                    FROM edit_history
                    WHERE undone = 0
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT 1
                    """
                ).fetchone()

        if not row:
            return None
        return {
            "id": row[0],
            "file_path": row[1],
            "source": row[2],
            "backup_path": row[3],
            "operation": row[4],
            "summary": row[5],
            "diff_preview": row[6] or "",
            "created_at": row[7],
            "undone": bool(row[8]),
        }

    def mark_edit_undone(self, edit_id: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE edit_history SET undone = 1 WHERE id = ?", (edit_id,))

    def search(
        self,
        query: str,
        n_results: int = 5,
        source_filter: Optional[str] = None,
        file_path_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_emb = self._get_embedding(query)

        effective_source = source_filter
        if not effective_source and file_path_filter:
            effective_source = os.path.basename(file_path_filter)

        with sqlite3.connect(self.db_path) as conn:
            if effective_source:
                cursor = conn.execute(
                    "SELECT id, source, file_type, location, text, metadata_json, embedding_json FROM document_chunks WHERE source = ?",
                    (effective_source,),
                )
            else:
                cursor = conn.execute(
                    "SELECT id, source, file_type, location, text, metadata_json, embedding_json FROM document_chunks"
                )
            rows = cursor.fetchall()

        if not rows:
            return []

        scored = []
        for row in rows:
            doc_id, source, file_type, location, text, meta_str, emb_str = row
            emb = json.loads(emb_str) if emb_str else []
            if query_emb and emb:
                score = cosine_similarity(query_emb, emb)
            else:
                query_words = set(query.lower().split())
                doc_words = set(text.lower().split())
                overlap = len(query_words & doc_words)
                score = overlap / max(1, len(query_words))

            meta = json.loads(meta_str) if meta_str else {}
            scored.append({
                "text": text,
                "metadata": meta,
                "score": round(score * 100, 1),
                "source": source,
                "location": location,
                "file_type": file_type,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:n_results]

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT COUNT(*) FROM document_chunks")
            return cur.fetchone()[0]

    def get_indexed_sources(self) -> List[Dict[str, Any]]:
        docs = self.get_documents()
        if docs:
            return docs
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                SELECT source, file_type, COUNT(*) as chunks, metadata_json
                FROM document_chunks
                GROUP BY source
                """
            )
            rows = cur.fetchall()

        result = []
        for source, file_type, chunk_count, meta_str in rows:
            meta = json.loads(meta_str) if meta_str else {}
            total = meta.get("total_pages") or meta.get("total_slides") or "N/A"
            result.append({
                "source": source,
                "file_type": file_type,
                "chunks": chunk_count,
                "total_pages_or_slides": total,
            })
        return result

    def delete_source(self, source_name: str) -> None:
        self.delete_document(source_name)

    def reset(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM document_chunks")
            conn.execute("DELETE FROM documents")

    # MARK: - Trained Skills, Personal Memory & To-Dos

    def upsert_trained_skill(
        self,
        trigger_phrase: str,
        category: str,
        steps_json: str,
        description: str = "",
        source: str = "seed",
        embedding: Optional[List[float]] = None,
        skill_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = skill_id or ("skill_" + hashlib.md5(f"{source}:{trigger_phrase.lower()}".encode()).hexdigest()[:12])
        now_iso = datetime.now().isoformat(timespec="seconds")

        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT trigger_phrase, description, embedding_json FROM trained_skills WHERE id = ?",
                (sid,),
            ).fetchone()

            if embedding is None:
                if row and row[0] == trigger_phrase and row[1] == description and row[2] and row[2] != "[]":
                    emb_str = row[2]
                else:
                    emb_vec = self._get_embedding(f"{trigger_phrase} — {description}")
                    emb_str = json.dumps(emb_vec)
            else:
                emb_str = json.dumps(embedding)

            if row:
                conn.execute(
                    """
                    UPDATE trained_skills
                    SET trigger_phrase = ?, category = ?, steps_json = ?, description = ?, embedding_json = ?, source = ?
                    WHERE id = ?
                    """,
                    (trigger_phrase, category, steps_json, description, emb_str, source, sid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO trained_skills
                    (id, trigger_phrase, category, steps_json, description, embedding_json, source, use_count, success_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                    """,
                    (sid, trigger_phrase, category, steps_json, description, emb_str, source, now_iso),
                )
        return {"id": sid, "trigger_phrase": trigger_phrase, "category": category, "source": source}

    def list_trained_skills(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, trigger_phrase, category, steps_json, description, source, use_count, success_count, created_at
                FROM trained_skills
                ORDER BY CASE source WHEN 'user_taught' THEN 0 WHEN 'learned' THEN 1 ELSE 2 END, success_count DESC, trigger_phrase ASC
                """
            ).fetchall()
        return [
            {
                "id": r[0],
                "trigger_phrase": r[1],
                "category": r[2],
                "steps_json": r[3],
                "description": r[4],
                "source": r[5],
                "use_count": r[6],
                "success_count": r[7],
                "created_at": r[8],
            }
            for r in rows
        ]

    def search_trained_skills(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, trigger_phrase, category, steps_json, description, embedding_json, source, use_count, success_count
                FROM trained_skills
                """
            ).fetchall()
        if not rows:
            return []

        q_low = (query or "").lower().strip()
        q_tokens = set(re.findall(r"[a-z0-9]{2,}", q_low))
        q_emb = self._get_embedding(query)

        scored = []
        for sid, trig, cat, steps_json, desc, emb_str, source, uses, succ in rows:
            emb = json.loads(emb_str) if emb_str else []
            cos = cosine_similarity(q_emb, emb) if (q_emb and emb) else 0.0
            t_tokens = set(re.findall(r"[a-z0-9]{2,}", f"{trig} {desc}".lower()))
            overlap = (len(q_tokens & t_tokens) / max(1, len(q_tokens | t_tokens))) if q_tokens else 0.0
            exact_bonus = 0.25 if (trig.lower() == q_low) else (0.10 if q_low in trig.lower() or trig.lower() in q_low else 0.0)
            taught_bonus = 0.05 if source == "user_taught" else 0.0
            score = cos * 0.78 + overlap * 0.22 + exact_bonus + taught_bonus
            scored.append({
                "id": sid,
                "trigger_phrase": trig,
                "category": cat,
                "steps_json": steps_json,
                "description": desc,
                "source": source,
                "use_count": uses,
                "success_count": succ,
                "score": round(score, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def reembed_trained_skills(self) -> int:
        """Recomputes embeddings for all trained_skills (e.g. after upgrading 1536 -> 2048 dim model)."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, trigger_phrase, description FROM trained_skills"
            ).fetchall()
            updated = 0
            for sid, trig, desc in rows:
                emb = self._get_embedding(f"{trig} {desc}".strip())
                if emb:
                    conn.execute(
                        "UPDATE trained_skills SET embedding_json = ? WHERE id = ?",
                        (json.dumps(emb), sid),
                    )
                    updated += 1
            conn.commit()
        return updated

    def record_skill_outcome(self, skill_id: str, success: bool = True) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE trained_skills
                SET use_count = use_count + 1,
                    success_count = success_count + ?
                WHERE id = ?
                """,
                (1 if success else 0, skill_id),
            )

    def delete_trained_skill(self, skill_id_or_trigger: str) -> int:
        q = (skill_id_or_trigger or "").strip()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM trained_skills WHERE id = ? OR LOWER(trigger_phrase) = LOWER(?)",
                (q, q),
            )
            return cur.rowcount

    def add_memory(self, fact: str, key: Optional[str] = None, category: str = "general") -> Dict[str, Any]:
        cleaned = (fact or "").strip()
        mem_key = (key or " ".join(cleaned.split()[:5])).strip()
        mid = f"mem_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO personal_memory (id, key, fact, category, created_at) VALUES (?, ?, ?, ?, ?)",
                (mid, mem_key, cleaned, category, now_iso),
            )
        return {"id": mid, "key": mem_key, "fact": cleaned, "category": category, "created_at": now_iso}

    def list_memories(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, key, fact, category, created_at FROM personal_memory ORDER BY created_at DESC"
            ).fetchall()
        return [
            {"id": r[0], "key": r[1], "fact": r[2], "category": r[3], "created_at": r[4]}
            for r in rows
        ]

    def delete_memory(self, memory_id_or_query: str) -> int:
        q = (memory_id_or_query or "").strip()
        if not q:
            return 0
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM personal_memory WHERE id = ?", (q,))
            if cur.rowcount > 0:
                return cur.rowcount
            cur = conn.execute(
                "DELETE FROM personal_memory WHERE LOWER(fact) LIKE ? OR LOWER(key) LIKE ?",
                (f"%{q.lower()}%", f"%{q.lower()}%"),
            )
            return cur.rowcount

    def add_todo(self, title: str, due: str = "") -> Dict[str, Any]:
        cleaned = (title or "").strip()
        tid = f"todo_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO todos (id, title, done, due, created_at) VALUES (?, ?, 0, ?, ?)",
                (tid, cleaned, due or "", now_iso),
            )
        return {"id": tid, "title": cleaned, "done": False, "due": due or "", "created_at": now_iso}

    def list_todos(self, include_done: bool = True) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            if include_done:
                rows = conn.execute(
                    "SELECT id, title, done, due, created_at FROM todos ORDER BY done ASC, created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title, done, due, created_at FROM todos WHERE done = 0 ORDER BY created_at DESC"
                ).fetchall()
        return [
            {"id": r[0], "title": r[1], "done": bool(r[2]), "due": r[3], "created_at": r[4]}
            for r in rows
        ]

    def complete_todo(self, todo_id_or_title: str) -> int:
        q = (todo_id_or_title or "").strip()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("UPDATE todos SET done = 1 WHERE id = ?", (q,))
            if cur.rowcount > 0:
                return cur.rowcount
            cur = conn.execute(
                "UPDATE todos SET done = 1 WHERE done = 0 AND LOWER(title) LIKE ?",
                (f"%{q.lower()}%",),
            )
            return cur.rowcount

    def toggle_todo(self, todo_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT done, title FROM todos WHERE id = ?", (todo_id,)).fetchone()
            if not row:
                return None
            new_done = 0 if row[0] else 1
            conn.execute("UPDATE todos SET done = ? WHERE id = ?", (new_done, todo_id))
            return {"id": todo_id, "title": row[1], "done": bool(new_done)}

    def delete_todo(self, todo_id_or_title: str) -> int:
        q = (todo_id_or_title or "").strip()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM todos WHERE id = ?", (q,))
            if cur.rowcount > 0:
                return cur.rowcount
            cur = conn.execute("DELETE FROM todos WHERE LOWER(title) LIKE ?", (f"%{q.lower()}%",))
            return cur.rowcount


class LocalVectorStore:
    """
    Unified Vector Store & Document Registry interface backed directly by SQLiteVectorStore.
    """

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "local_docs",
        llm_client: Optional[Any] = None,
    ):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        db_path = os.path.join(persist_directory, "vectors.db")
        self.sqlite_store = SQLiteVectorStore(db_path=db_path, llm_client=llm_client)
        self.backend = "sqlite"

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        return self.sqlite_store.add_chunks(chunks)

    def index_file(self, file_path: str) -> Dict[str, Any]:
        return self.sqlite_store.index_file(file_path)

    def get_documents(self) -> List[Dict[str, Any]]:
        return self.sqlite_store.get_documents()

    def delete_document(self, file_path_or_source: str) -> None:
        self.sqlite_store.delete_document(file_path_or_source)

    def record_edit(
        self,
        edit_id: str,
        file_path: str,
        source: str,
        backup_path: str,
        operation: str,
        summary: str,
        diff_preview: str = "",
    ) -> None:
        self.sqlite_store.record_edit(
            edit_id=edit_id,
            file_path=file_path,
            source=source,
            backup_path=backup_path,
            operation=operation,
            summary=summary,
            diff_preview=diff_preview,
        )

    def get_edit_history(self, file_path: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        return self.sqlite_store.get_edit_history(file_path=file_path, limit=limit)

    def get_undoable_edit(
        self,
        edit_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        return self.sqlite_store.get_undoable_edit(edit_id=edit_id, file_path=file_path)

    def mark_edit_undone(self, edit_id: str) -> None:
        self.sqlite_store.mark_edit_undone(edit_id)

    def search(
        self,
        query: str,
        n_results: int = 5,
        source_filter: Optional[str] = None,
        file_path_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.sqlite_store.search(
            query,
            n_results=n_results,
            source_filter=source_filter,
            file_path_filter=file_path_filter,
        )

    def count(self) -> int:
        return self.sqlite_store.count()

    def get_indexed_sources(self) -> List[Dict[str, Any]]:
        return self.sqlite_store.get_indexed_sources()

    def delete_source(self, source_name: str) -> None:
        self.sqlite_store.delete_source(source_name)

    def reset(self) -> None:
        self.sqlite_store.reset()

    def upsert_trained_skill(self, *args, **kwargs) -> Dict[str, Any]:
        return self.sqlite_store.upsert_trained_skill(*args, **kwargs)

    def list_trained_skills(self) -> List[Dict[str, Any]]:
        return self.sqlite_store.list_trained_skills()

    def search_trained_skills(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        return self.sqlite_store.search_trained_skills(query, top_k=top_k)

    def reembed_trained_skills(self) -> int:
        return self.sqlite_store.reembed_trained_skills()

    def record_skill_outcome(self, skill_id: str, success: bool = True) -> None:
        self.sqlite_store.record_skill_outcome(skill_id, success=success)

    def delete_trained_skill(self, skill_id_or_trigger: str) -> int:
        return self.sqlite_store.delete_trained_skill(skill_id_or_trigger)

    def add_memory(self, fact: str, key: Optional[str] = None, category: str = "general") -> Dict[str, Any]:
        return self.sqlite_store.add_memory(fact, key=key, category=category)

    def list_memories(self) -> List[Dict[str, Any]]:
        return self.sqlite_store.list_memories()

    def delete_memory(self, memory_id_or_query: str) -> int:
        return self.sqlite_store.delete_memory(memory_id_or_query)

    def add_todo(self, title: str, due: str = "") -> Dict[str, Any]:
        return self.sqlite_store.add_todo(title, due=due)

    def list_todos(self, include_done: bool = True) -> List[Dict[str, Any]]:
        return self.sqlite_store.list_todos(include_done=include_done)

    def complete_todo(self, todo_id_or_title: str) -> int:
        return self.sqlite_store.complete_todo(todo_id_or_title)

    def toggle_todo(self, todo_id: str) -> Optional[Dict[str, Any]]:
        return self.sqlite_store.toggle_todo(todo_id)

    def delete_todo(self, todo_id_or_title: str) -> int:
        return self.sqlite_store.delete_todo(todo_id_or_title)
