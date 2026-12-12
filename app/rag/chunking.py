"""Structure-aware text chunking.

Splits on paragraphs, keeps the current markdown heading as the chunk's `section`,
packs paragraphs up to `size` characters, and carries `overlap` characters of the
previous chunk forward so a fact split across a boundary is still retrievable.
"""
import re
from dataclasses import dataclass

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TextChunk:
    text: str
    section: str | None = None
    page: int | None = None


def _split_long(paragraph: str, size: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    parts, buf = [], ""
    for sent in _SENTENCE.split(paragraph):
        while len(sent) > size:              # a single huge "sentence": hard split
            if buf:
                parts.append(buf); buf = ""
            parts.append(sent[:size]); sent = sent[size:]
        if buf and len(buf) + 1 + len(sent) > size:
            parts.append(buf); buf = sent
        else:
            buf = f"{buf} {sent}".strip()
    if buf:
        parts.append(buf)
    return parts


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    cut = text[-overlap:]
    space = cut.find(" ")               # start the overlap on a word boundary
    return cut[space + 1:] if 0 <= space < len(cut) - 1 else cut


def chunk_text(text: str, size: int = 800, overlap: int = 150, page: int | None = None) -> list[TextChunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[TextChunk] = []
    section: str | None = None
    buf, fresh = "", False   # fresh = buf holds text not yet emitted in any chunk

    def flush(carry: bool):
        nonlocal buf, fresh
        if fresh and buf.strip():
            chunks.append(TextChunk(buf.strip(), section, page))
        buf, fresh = (_tail(buf, overlap) if carry else ""), False

    for raw in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = raw.strip()
        if not para:
            continue
        lines = para.split("\n")
        m = _HEADING.match(lines[0])
        if m:
            flush(carry=False)              # never carry overlap across sections
            section = m.group(1).strip()[:300]
            para = "\n".join(lines[1:]).strip()
            if not para:
                continue
        for piece in _split_long(para, size - overlap):
            if fresh and len(buf) + 2 + len(piece) > size:
                flush(carry=True)
            buf = f"{buf}\n\n{piece}" if buf else piece
            fresh = True
    flush(carry=False)
    return chunks
