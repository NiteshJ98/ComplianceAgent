# import chromadb
#
# _col = chromadb.PersistentClient(path="chroma_db").get_collection("policy")
# MAX_DISTANCE = 0.6   # cosine distance; lower = more similar. We'll tune this.
#
# def search_policy(query: str, k: int = 3) -> str:
#     res = _col.query(query_texts=[query], n_results=k)
#     lines = []
#     for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
#         print(f"   [retrieval] policy {meta['policy_id']} distance={dist:.3f}")
#         if dist <= MAX_DISTANCE:
#             lines.append(f"[Policy {meta['policy_id']}] {doc}")
#     return "\n".join(lines) or "No matching policy found."

import chromadb
_col= chromadb.PersistentClient(path="chroma_db").get_collection("policy")
MAX_DISTANCE=0.6


def search_policy_hits(query: str, k: int=3) ->list[dict]:
    res=_col.query(query_texts=[query], n_results=k)
    hits=[]
    for doc, meta,dist in zip(res["documents"][0], res["metadatas"][0],res["distances"][0]):
        print(f"   [retrieval] policy {meta['policy_id']} distance={dist:.3f}")
        if dist<= MAX_DISTANCE:
            hits.append({"policy_id":meta["policy_id"],"text":doc, "distance":round(dist,3)})
    return hits

def search_policy(query: str, k: int=3) -> str:
    hits=search_policy_hits(query, k)
    return "\n".join(f"[Policy {h['policy_id']}] {h['text']}" for h in hits) or "No matching policy found."