from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import json

embeddings = HuggingFaceEmbeddings(
  model_name = "BAAI/bge-small-zh-v1.5"
)

results = FAISS.load_local(
  "./data/faiss_db",
  embeddings,
  allow_dangerous_deserialization=True
)

while 1 :
    content = results.similarity_search_with_score(
      query=input("请输入你的问题:"),
      k=4,
    )
    for doc,score in content:
        cosine = 1-score / 2
        print(f"距离：{score:.3f} | 余弦相似度：{cosine:.3f}"  )
        print(f"来源：{doc.metadata.get("source","未知")}")
        print(f"类别：{doc.metadata['category']} | 块号：{doc.metadata['chunk_id']}")
        print(doc.page_content[:40])
        print("-" * 60)






