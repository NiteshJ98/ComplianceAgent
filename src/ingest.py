import re
import chromadb
from pypdf import PdfReader

PDF_PATH="data/sample_policy.pdf"


reader = PdfReader(PDF_PATH)
full_text="\n".join((page.extract_text() or "") for page in reader.pages)


# parts= re.split(r"\n(=\d+\.\d+\s)",full_text)
# chunks=[]
# for part in parts:
#     m = re.match(r"(\d+\.\d+)\s+(.*)",part,flags=re.S)
#     if m:
#         clause_id, body=m.group(1), m.group(2)
#         body=" ".join(body.split())
#         chunks.append((clause_id,body))
#
# print(f"Extracted {len(chunks)} clauses")

# 2. Chunk by clause: split anywhere a clause number like "1.1 " or "4.2 " begins
parts = re.split(r"(?:^|\s+)(?=\d+\.\d+\s)", full_text.strip())
chunks = []
for part in parts:
    m = re.match(r"(\d+\.\d+)\s+(.*)", part.strip(), flags=re.S)
    if m:
        clause_id, body = m.group(1), m.group(2)
        body = " ".join(body.split())  # collapse line breaks and extra spaces
        chunks.append((clause_id, body))

print(f"Extracted {len(chunks)} clauses")

db = chromadb.PersistentClient(path="chroma_db")
db.delete_collection("policy") if "policy" in [c.name for c in db.list_collections()] else None
col = db.create_collection("policy",metadata={"hnsw:space":"cosine"})

col.add(
    ids=[f"clause-{cid}" for cid, _ in chunks],
    documents=[body for _, body in chunks],
    metadatas=[{"policy_id": cid, "source": PDF_PATH} for cid,_ in chunks],
)
print("Stored in ChromaDB")