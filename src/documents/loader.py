# =============================================================================
# RAG Agent — Document Loader
# =============================================================================
# Supports: PDF, MD, TXT, DOCX, PPTX
# =============================================================================

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

from llama_index.core import Document
from llama_index.readers.file import (
    PDFReader,
    DocxReader,
    PptxReader,
    MarkdownReader,
    FlatReader,
)


class DocumentLoader:
    """Load documents from a directory into LlamaIndex Document objects."""

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".md",
        ".txt",
        ".docx",
        ".pptx",
    }

    def __init__(self, data_dir: str | Path = "./data") -> None:
        self.data_dir = Path(data_dir)
        self._readers = {
            ".pdf": PDFReader(),
            ".md": MarkdownReader(),
            ".txt": FlatReader(),
            ".docx": DocxReader(),
            ".pptx": PptxReader(),
        }

    def load(self, recursive: bool = True) -> List[Document]:
        """Load all supported documents from the data directory."""
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            return []

        pattern = "**/*" if recursive else "*"
        documents: List[Document] = []

        for file_path in sorted(self.data_dir.glob(pattern)):
            if file_path.is_dir():
                continue
            ext = file_path.suffix.lower()
            if ext not in self.SUPPORTED_EXTENSIONS:
                continue

            try:
                docs = self._load_single_file(file_path)
                for doc in docs:
                    doc.metadata = {
                        **doc.metadata,
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "file_type": ext,
                    }
                documents.extend(docs)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] Skipping {file_path}: {exc}")

        return documents

    def load_single(self, file_path: str | Path) -> List[Document]:
        """Load a single uploaded file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")

        docs = self._load_single_file(path)
        for doc in docs:
            doc.metadata = {
                **doc.metadata,
                "source": str(path),
                "file_name": path.name,
                "file_type": ext,
            }
        return docs

    def _load_single_file(self, file_path: Path) -> List[Document]:
        """Load a single file using the appropriate reader.

        Different readers use different parameter names (file vs file_path),
        so we inspect the signature and pass accordingly.
        """
        ext = file_path.suffix.lower()
        reader = self._readers[ext]

        if hasattr(reader, "load_data"):
            import inspect

            sig = inspect.signature(reader.load_data)
            if "file_path" in sig.parameters:
                docs = reader.load_data(file_path=file_path)
            elif "file" in sig.parameters:
                docs = reader.load_data(file=file_path)
            else:
                docs = reader.load_data(file_path)
        elif hasattr(reader, "load"):
            docs = reader.load(file_path=file_path)
        else:
            raise AttributeError(
                f"Reader {type(reader).__name__} has no load/load_data method"
            )

        return docs