import os
import logging
from pathlib import Path

from tqdm import tqdm
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

PAPERS_DIR = Path("./papers")
DB_DIR = Path("./arc_database")


def main():
    if not PAPERS_DIR.exists():
        print(f"Error: Papers directory '{PAPERS_DIR}' not found.")
        return

    pdf_files = sorted([f for f in PAPERS_DIR.iterdir() if f.suffix.lower() == ".pdf"])
    if not pdf_files:
        print(f"No PDF files found in '{PAPERS_DIR}'.")
        return

    print(f"Found {len(pdf_files)} PDF(s). Starting processing...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", ". ", " ", ""],
    )

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

    all_chunks = []

    for pdf_path in tqdm(pdf_files, desc="Processing PDFs", unit="file"):
        try:
            loader = PyMuPDFLoader(str(pdf_path))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = pdf_path.name
                if "page" not in doc.metadata:
                    doc.metadata["page"] = doc.metadata.get("page_number", 0)

            chunks = text_splitter.split_documents(documents)
            all_chunks.extend(chunks)

        except Exception as e:
            logging.warning(f"Skipping '{pdf_path.name}' due to error: {e}")
            continue

    if not all_chunks:
        print("No valid chunks extracted. Exiting.")
        return

    print(f"Total chunks extracted: {len(all_chunks)}. Building vector store...")

    DB_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )

    print(f"Vector store built and persisted to '{DB_DIR}'.")


if __name__ == "__main__":
    main()
