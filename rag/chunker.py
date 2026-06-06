"""
Markdown-aware text chunker.
Splits on headings first, then paragraphs, then sentences.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks, respecting markdown structure."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=[
            "\n## ",    # h2 headings — best split point in docs
            "\n### ",   # h3 headings
            "\n#### ",  # h4
            "\n\n",     # paragraph breaks
            "\n",       # line breaks
            ". ",       # sentence ends
            " ",        # words
            "",         # characters (last resort)
        ],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    # Filter noise: skip very short chunks
    return [c.strip() for c in chunks if len(c.strip()) > 80]
