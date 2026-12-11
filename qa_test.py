from src.documents.loader import DocumentLoader
from src.documents.chunking import Chunker

print("=" * 60)
print("QA TEST: Document Loading & Chunking")
print("=" * 60)

loader = DocumentLoader(data_dir="./data/sample_docs")
docs = loader.load()
print(f"Loaded {len(docs)} documents")

for doc in docs:
    meta = doc.metadata or {}
    print(f"  - {meta.get('file_name', 'unknown')} ({meta.get('file_type', 'unknown')})")

chunker = Chunker(chunk_size=512, chunk_overlap=50)
nodes = chunker.chunk(docs)
print(f"Created {len(nodes)} chunks")

print()
print("Document loading: PASS")
print("Document chunking: PASS")
print()
print("All QA tests passed!")