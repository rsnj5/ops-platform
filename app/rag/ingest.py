"""Document ingestion: extract text -> chunk -> embed -> store."""
import hashlib
import io
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import audit
from app.logging import log
from app.models import Chunk, Document
from app.rag.chunking import TextChunk, chunk_text
from app.rag.embeddings import Embedder

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".log", ".json", ".yaml", ".yml"}
ALLOWED_EXT = TEXT_EXT | {".pdf"}


class IngestError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code, self.message = status_code, message


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise IngestError(415, f"unsupported file type {ext!r}; allowed: {sorted(ALLOWED_EXT)}")
    if ext == ".pdf":
        from pypdf import PdfReader
        try:
            reader = PdfReader(io.BytesIO(data))
            return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        except Exception as exc:
            raise IngestError(422, f"could not read PDF: {exc}") from exc
    try:
        return [(None, data.decode("utf-8"))]
    except UnicodeDecodeError as exc:
        raise IngestError(422, "text files must be UTF-8") from exc


def ingest(db: Session, embedder: Embedder, *, filename: str, data: bytes, title: str | None,
           actor: str, access_level: str = "employee", chunk_size: int = 800,
           chunk_overlap: int = 150) -> Document:
    digest = hashlib.sha256(data).hexdigest()
    if db.execute(select(Document.id).where(Document.content_hash == digest)).first():
        raise IngestError(409, "this document is already indexed")

    pieces: list[TextChunk] = []
    for page, text in extract_pages(filename, data):
        pieces.extend(chunk_text(text, chunk_size, chunk_overlap, page=page))
    if not pieces:
        raise IngestError(422, "no extractable text in document")

    # Prefix the title/section so each chunk embeds with its context.
    title = (title or Path(filename).stem.replace("_", " ").replace("-", " ").title())[:300]
    vectors = embedder.embed_documents(
        [f"{title}. {p.section or ''}\n{p.text}" for p in pieces]
    )
    doc = Document(title=title, filename=filename[:300], content_hash=digest, access_level=access_level,
                   embedding_model=embedder.name, uploaded_by=actor)
    doc.chunks = [Chunk(ordinal=i, section=p.section, page=p.page, text=p.text, embedding=v)
                  for i, (p, v) in enumerate(zip(pieces, vectors))]
    db.add(doc)
    db.flush()
    audit.record(db, actor, "document_ingested", None, document_id=doc.id, title=title,
                 chunks=len(pieces), access_level=access_level, embedding_model=embedder.name)
    db.commit()
    log.info("document_ingested", document_id=doc.id, chunks=len(pieces))
    return doc


def seed_directory(db: Session, embedder: Embedder, directory: str, **kw) -> int:
    n = 0
    for path in sorted(Path(directory).glob("*")):
        if path.suffix.lower() in ALLOWED_EXT and path.is_file():
            try:
                ingest(db, embedder, filename=path.name, data=path.read_bytes(), title=None,
                       actor="system", **kw)
                n += 1
            except IngestError as exc:
                db.rollback()
                log.warning("seed_skipped", file=path.name, reason=exc.message)
    return n
