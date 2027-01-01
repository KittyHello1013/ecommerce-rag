from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import json

""" with open("./data/chunks.json",encoding="utf-8") as f:
    records = json.load(f)

doc = [
  Document(
      page_content=r["text"],
      metadata = {
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "category": r["category"],
    },
  )
  for r in records
       ]

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

db = FAISS.from_documents(doc,embeddings)
db.save_local("./data/faiss_index")
print("构建faiss完成，共",db.index.ntotal)
print("向量数：", db.index.ntotal)   # 应等于 chunks.json 的条数
print("维度：", db.index.d) """

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

db_now = FAISS.load_local(
  "./data/faiss_index",
  embeddings,
  allow_dangerous_deserialization=True
)

result = db_now.similarity_search_with_score(
    "滤网和边刷多久更换一次",
    k=3
)

for doc,score in result:
    cosine = 1 - score / 2
    print(f"距离：{score:.3f} | 余弦相似度：{cosine:.3f}")
    print(f"来源：{doc.metadata.get('source', '未知')}")
    print(f"类别：{doc.metadata['category']} | 块号：{doc.metadata['chunk_id']}")
    print(doc.page_content[:40])
    print("-" * 60)
