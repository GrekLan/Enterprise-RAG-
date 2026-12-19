from typing import List
import logfire


def _split_long_block(block: str, chunk_size: int) -> List[str]:
    """Break an oversized block on single newlines, then word boundaries."""
    parts: List[str] = []
    lines = block.split("\n")
    buf = ""
    for line in lines:
        if len(line) > chunk_size:
            if buf.strip():
                parts.append(buf.strip())
                buf = ""
            # Hard-split very long single line on spaces
            start = 0
            while start < len(line):
                end = min(start + chunk_size, len(line))
                if end < len(line):
                    ws = line.rfind(" ", start, end)
                    if ws > start:
                        end = ws
                piece = line[start:end].strip()
                if piece:
                    parts.append(piece)
                start = end
        elif len(buf) + len(line) + 1 <= chunk_size:
            buf = f"{buf}\n{line}" if buf else line
        else:
            if buf.strip():
                parts.append(buf.strip())
            buf = line
    if buf.strip():
        parts.append(buf.strip())
    return parts


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    Simple semantic-ish chunker that splits by paragraphs and enforces chunk_size
    even for PDFs/HTML lacking double-newline paragraph breaks.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")
        segments: List[str] = []
        for p in paragraphs:
            if len(p) > chunk_size:
                segments.extend(_split_long_block(p, chunk_size))
            elif p.strip():
                segments.append(p)

        chunks = []
        current_chunk = ""

        for p in segments:
            if len(current_chunk) + len(p) < chunk_size:
                current_chunk += p + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = p + "\n\n"

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        valid_chunks = [c for c in chunks if c.strip()]
        logfire.info(f"✅ Generated {len(valid_chunks)} chunks")
        return valid_chunks
