from pathlib import Path
from typing import List, Dict, Any

import fitz
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = Path("./arc_database")
PAPERS_DIR = Path("./papers")

EMBEDDINGS = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")


def search_local_papers(query: str, top_k: int = 8) -> str:
    """Search the local paper vector database for chunks semantically similar to the query.

    This is a PRELIMINARY retrieval step. The returned chunks may contain incomplete
    tables or truncated numbers. When the user asks for specific metrics, accuracy
    scores, F1 scores, mAP, or any precise numerical results, you MUST follow up by
    calling read_pdf_page on the relevant source and page to read the FULL original
    text and verify the exact numbers.

    Args:
        query: The user's natural language search query.
        top_k: Number of most relevant chunks to retrieve (default 8 for broader coverage).

    Returns:
        A formatted string containing the retrieved chunks with source and page info,
        or an error message if the database is not found.
    """
    if not DB_DIR.exists():
        return "Error: Local vector database not found. Please run build_db.py first."

    vectorstore = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=EMBEDDINGS,
    )

    results = vectorstore.similarity_search(query, k=top_k)
    if not results:
        return "No relevant content found in the local papers."

    formatted = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", doc.metadata.get("page_number", "N/A"))
        content = doc.page_content.strip()
        formatted.append(
            f"--- Result {i} ---\n"
            f"Source: {source}  |  Page: {page}\n"
            f"{content}\n"
        )

    formatted.append(
        "\n[INSTRUCTION TO ASSISTANT] If the user's question involves specific "
        "numerical metrics, accuracy scores, or experimental results, and the "
        "retrieved chunks above seem incomplete or ambiguous, you MUST call "
        "read_pdf_page for the relevant source file and page number(s) to read "
        "the complete original text and verify the exact numbers before answering."
    )

    return "\n".join(formatted)


def read_pdf_page(filename: str, page_num: int) -> str:
    """Read a specific page from a PDF in the ./papers directory.

    Args:
        filename: The PDF file name (e.g., 'paper.pdf').
        page_num: The human-readable page number (1-based).

    Returns:
        The plain text of that page, or an error message string.
    """
    pdf_path = PAPERS_DIR / filename
    if not pdf_path.exists():
        return f"Error: File '{filename}' not found in '{PAPERS_DIR}'."

    try:
        doc = fitz.open(str(pdf_path))
        fitz_page = page_num - 1  # fitz is 0-indexed

        if fitz_page < 0 or fitz_page >= doc.page_count:
            doc.close()
            return (
                f"Error: Page {page_num} is out of range. "
                f"Valid pages are 1 to {doc.page_count}."
            )

        page = doc.load_page(fitz_page)
        text = page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        return f"Error: Failed to read '{filename}' page {page_num}: {e}"


tools_schema: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_local_papers",
            "description": (
                "Step 1 - RETRIEVE: Search the local academic paper knowledge base "
                "for content semantically related to a query. Use this as the FIRST "
                "tool when the user asks about any topic in the papers. Returns "
                "formatted text chunks with source file names and page numbers. "
                "IMPORTANT: If the user's question asks for specific metrics, "
                "accuracy scores, F1 scores, mAP, experimental results, or any "
                "precise numerical data, you MUST treat this as only a preliminary "
                "search. After getting results, immediately call read_pdf_page on "
                "the most relevant page(s) to read the COMPLETE original text and "
                "verify exact numbers. NEVER answer with metrics based solely on "
                "retrieval snippets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A clear, natural language query summarizing what "
                            "the user is looking for (e.g., 'multi-task learning "
                            "weight allocation methods')."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": (
                            "Maximum number of most relevant text chunks to return. "
                            "Default is 8. Increase if broader coverage is needed."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf_page",
            "description": (
                "Step 2 - VERIFY: Open a specific PDF file and extract the plain "
                "text of a single page. This tool is CRITICAL for verifying exact "
                "numerical metrics, accuracy scores, F1 scores, mAP, experimental "
                "results, tables, formulas, or code snippets. You MUST call this "
                "tool AFTER search_local_papers whenever the user asks for precise "
                "numbers or data. Read the complete original page text to confirm "
                "the exact values before including them in your answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": (
                            "The exact file name of the PDF in the ./papers folder "
                            "(e.g., '2105.08919v1.pdf'). Get this from the search results."
                        ),
                    },
                    "page_num": {
                        "type": "integer",
                        "description": (
                            "The human-readable page number to read (starting from 1). "
                            "Get this from the search results metadata."
                        ),
                    },
                },
                "required": ["filename", "page_num"],
            },
        },
    },
]
