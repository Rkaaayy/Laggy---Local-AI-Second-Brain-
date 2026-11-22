import re
import math
import time
import uuid
import threading
from pathlib import Path
import ollama
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector,
)


BASE_DIR = Path(__file__).resolve().parent.parent
STANDARD_DIR = BASE_DIR / "data" / "standard_docs"
VAULT_DIR = BASE_DIR / "data" / "vault_docs"

# Strictly connect to localhost (127.0.0.1)
QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION_NAME = "personal_knowledge"
EMBED_MODEL = "nomic-embed-text"  

client = QdrantClient(url=QDRANT_URL)

SUPPORTED_EXTS = [".txt", ".md", ".pdf", ".py", ".csv", ".json", ".log", ".docx"]

# Words that mean "the document I just gave you" even when the filename isn't mentioned.
DOC_WORDS = {"transcript", "document", "doc", "file", "pdf", "upload", "uploaded", "attached",
             "attachment", "resume", "cv", "report", "marksheet", "grades", "certificate", "paper"}
RECENT_WINDOW_SEC = 6 * 3600
STOPWORDS = {
    "the", "and", "for", "are", "was", "with", "that", "this", "what", "which", "who", "how", "when",
    "where", "why", "can", "you", "your", "from", "have", "has", "had", "not", "but", "all", "any",
    "about", "into", "tell", "show", "give", "find", "check", "read", "look", "please", "mine", "own",
    "does", "did", "its", "get", "got", "out", "our", "their", "them", "then", "than", "there", "here",
    "would", "could", "should", "just", "like", "need", "want", "know", "say", "said", "also", "some",
}

_ingest_lock = threading.Lock()
_indexed_sig: dict[str, tuple] = {}


def init_vector_db():
    """Creates the Qdrant collection if it doesn't exist yet (nomic-embed-text uses 768 dimensions)."""
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )
        print(f"[+] Created Qdrant collection: {COLLECTION_NAME}")


def read_file_text(file_path: Path) -> str:
    """Extracts plain text from PDF, DOCX and text-like files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        try:
            import docx  # python-docx
        except ImportError:
            print("  [!] python-docx not installed; run: pip install python-docx")
            return ""
        d = docx.Document(str(file_path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    return file_path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Line-aware chunker. PDF tables (e.g. transcripts) are one row per line, so rows are never split."""
    lines = []
    for line in text.splitlines():
        line = line.rstrip()
        while len(line) > chunk_size:  # a single giant line: hard split
            lines.append(line[:chunk_size])
            line = line[chunk_size - overlap:]
        lines.append(line)

    chunks, current, size = [], [], 0
    for line in lines:
        if size + len(line) + 1 > chunk_size and current:
            chunks.append("\n".join(current).strip())
            # carry the tail of the previous chunk forward as overlap
            tail, tail_size = [], 0
            for prev in reversed(current):
                if tail_size + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_size += len(prev) + 1
            current, size = tail, tail_size
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current).strip())
    return [c for c in chunks if c]


def _embed_batch(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 16):
        vectors.extend(ollama.embed(model=EMBED_MODEL, input=texts[i:i + 16])["embeddings"])
    return vectors


def ingest_file(file_path: Path, clearance_level: str, force: bool = False) -> int:
    """Indexes ONE file synchronously (replacing its previous chunks).
    Returns the chunk count, 0 if no text could be extracted, -1 if unchanged since last index."""
    file_path = Path(file_path)
    with _ingest_lock:
        stat = file_path.stat()
        sig = (stat.st_mtime_ns, stat.st_size, clearance_level)
        if not force and _indexed_sig.get(str(file_path)) == sig:
            return -1  # duplicate watcher event

        text = read_file_text(file_path)
        if not text or not text.strip():
            print(f"  [-] Skipped {file_path.name} (no extractable text - scanned/image-only PDF?)")
            return 0
        chunks = chunk_text(text)
        if not chunks:
            return 0

        # embed filename + chunk so queries like "my transcript" match the right file
        vectors = _embed_batch([f"{file_path.stem}\n{c}" for c in chunks])

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=FilterSelector(filter=Filter(must=[
                FieldCondition(key="filename", match=MatchValue(value=file_path.name))
            ])),
        )
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{clearance_level}/{file_path.name}_{idx}")),
                vector=vec,
                payload={
                    "filename": file_path.name,
                    "text": chunk,
                    "clearance": clearance_level,
                    "chunk_index": idx,
                    "uploaded_at": stat.st_mtime,
                },
            )
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        _indexed_sig[str(file_path)] = sig
        print(f"  -> Indexed {file_path.name} ({len(chunks)} chunks) [Clearance: {clearance_level}]")
        return len(chunks)


def ingest_folder(folder_path: Path, clearance_level: str):
    if not folder_path.exists():
        print(f"  [!] Folder not found: {folder_path}")
        return
    for file_path in folder_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTS:
            try:
                ingest_file(file_path, clearance_level)
            except Exception as e:
                print(f"  [!] Failed to index {file_path.name}: {e}")


def _scroll_all(search_filter) -> list:
    points, offset = [], None
    while True:
        res, offset = client.scroll(
            collection_name=COLLECTION_NAME, scroll_filter=search_filter,
            limit=256, offset=offset, with_payload=True, with_vectors=False,
        )
        points.extend(res)
        if offset is None or len(points) >= 5000:
            return points


def retrieve_context(query: str, allowed_clearances: list[str] = None, top_k: int = 6, max_chars: int = 8000) -> str:
    """Hybrid retrieval: keyword overlap + vector search + filename / 'the file I just uploaded' resolution."""
    if allowed_clearances is None:
        allowed_clearances = ["standard"]
    search_filter = Filter(should=[FieldCondition(key="clearance", match=MatchValue(value=l)) for l in allowed_clearances])

    q_lower = query.lower()
    tokens = [t for t in dict.fromkeys(re.findall(r"[a-z0-9]+", q_lower)) if len(t) >= 3 and t not in STOPWORDS]

    try:
        all_points = [pt.payload for pt in _scroll_all(search_filter)]
    except Exception as e:
        print(f"  [!] Qdrant scroll error: {e}")
        all_points = []

    ordered: list[dict] = []  # priority order
    seen = set()

    def add(p):
        key = (p.get("filename"), p.get("chunk_index"))
        if key not in seen:
            seen.add(key)
            ordered.append(p)

    # 1. Keyword overlap (catches exact rows like a course name inside a transcript table)
    if tokens:
        need = max(2, math.ceil(len(tokens) / 2)) if len(tokens) >= 2 else 1
        scored = []
        for p in all_points:
            text = p.get("text", "").lower()
            score = sum(1 for t in tokens if t in text)
            if score >= need:
                scored.append((score, p))
        scored.sort(key=lambda x: -x[0])
        for _, p in scored[:3]:
            add(p)

    # 2. Vector search
    try:
        query_vec = ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
        hits = client.query_points(collection_name=COLLECTION_NAME, query=query_vec,
                                   query_filter=search_filter, limit=top_k).points
        for hit in hits:
            add(hit.payload)
    except Exception as e:
        print(f"  [!] Vector search error: {e}")

    # 3. Whole-file inclusion: filename mentioned, or "the transcript/file/pdf" -> most recent upload
    by_file: dict[str, list[dict]] = {}
    for p in all_points:
        by_file.setdefault(p.get("filename", "unknown"), []).append(p)

    target_files = []
    for fname in by_file:
        stem_tokens = [t for t in re.findall(r"[a-z0-9]+", Path(fname).stem.lower()) if len(t) >= 3 and t not in STOPWORDS]
        if Path(fname).stem.lower() in q_lower or fname.lower() in q_lower or any(t in tokens for t in stem_tokens):
            target_files.append(fname)
    if not target_files and by_file and (set(re.findall(r"[a-z]+", q_lower)) & DOC_WORDS):
        newest = max(by_file, key=lambda f: max(c.get("uploaded_at", 0) for c in by_file[f]))
        if time.time() - max(c.get("uploaded_at", 0) for c in by_file[newest]) < RECENT_WINDOW_SEC:
            target_files.append(newest)
    for fname in target_files:
        for p in sorted(by_file[fname], key=lambda c: c.get("chunk_index", 0)):
            add(p)

    # 4. Apply the character budget in priority order, then render grouped, in document order
    chosen, used = [], 0
    for p in ordered:
        n = len(p.get("text", ""))
        if used + n > max_chars and chosen:
            continue
        chosen.append(p)
        used += n
    if not chosen:
        return "No relevant local files retrieved."

    grouped: dict[str, list[dict]] = {}
    for p in chosen:
        grouped.setdefault(p.get("filename", "unknown"), []).append(p)
    blocks = []
    for fname, chunks in grouped.items():
        chunks.sort(key=lambda c: c.get("chunk_index", 0))
        body = "\n...\n".join(c.get("text", "") for c in chunks)
        blocks.append(f"[{fname} | Clearance: {chunks[0].get('clearance', 'standard')}]\n{body}")
    return "\n\n".join(blocks)
