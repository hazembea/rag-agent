from pathlib import Path
from src.documents.loader import DocumentLoader
from src.documents.chunking import Chunker
from src.vectorstore.store import VectorStore

docs_dir = Path('./data/sample_docs')
files = [
    'company_policy.txt',
    'test_hr_policy.txt',
    'test_product_guide.md',
    'test_security_policy.docx'
]

loader = DocumentLoader(data_dir=str(docs_dir))
chunker = Chunker(chunk_size=512, chunk_overlap=50)
vs = VectorStore()
vs.reset()

total_chunks = 0
for f in files:
    file_path = docs_dir / f
    if not file_path.exists():
        print('[NOT FOUND]: ' + f)
        continue
    docs = loader.load_single(str(file_path))
    nodes = chunker.chunk(docs)
    vs.insert_nodes(nodes)
    total_chunks += len(nodes)
    print('[OK]: ' + f + ' | ' + str(len(docs)) + ' docs -> ' + str(len(nodes)) + ' chunks')

print('')
print('[TOTAL] Chunks indexed: ' + str(total_chunks))
print('[TOTAL] Collection count: ' + str(vs.get_collection_count()))
print('SUCCESS: All documents indexed!')