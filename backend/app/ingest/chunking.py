import re

_HDR_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking: pack paragraphs up to `size` chars, carry `overlap` tail."""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > size:  # hard-split oversized paragraph
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap :]
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p if overlap else p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_markdown(md: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Heading-aware chunking: split on Markdown headings and prepend active section breadcrumbs."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[str] = []
    buf: list[str] = []

    for line in md.splitlines():
        m = _HDR_RE.match(line.strip())
        if m:
            if buf:
                sections.append((" > ".join(heading_stack), "\n".join(buf).strip()))
                buf = []
            level = len(m.group(1))
            title = m.group(2).strip().strip("*_")
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
        else:
            buf.append(line)
    if buf:
        sections.append((" > ".join(heading_stack), "\n".join(buf).strip()))

    out: list[str] = []
    for crumb, body in sections:
        if not body:
            continue
        prefix = f"[{crumb}]\n" if crumb else ""
        max_body = max(300, size - len(prefix))
        for piece in chunk_text(body, size=max_body, overlap=overlap):
            out.append(f"{prefix}{piece}")
    return out
