from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import json

# 打开chunk文件，将json文件读入存为records
with open("./data/chunks.json","r",encoding="utf-8") as f:
  records = json.load(f)

# 将读取的文件进行清洗，变为document文件类型
documents = [
  Document(
    page_content = r["text"],
    metadata = {
      "source" : r["source"],
      "chunk_id" : r["chunk_id"],
      "category" : r["category"],
    },
  )
  for r in records
]

""" print(documents[0].page_content) """

# 嵌入模型
embedings = HuggingFaceEmbeddings(
  model_name = "BAAI/bge-small-zh-v1.5",
)

# 建立索引库
index_db = FAISS.from_documents(documents,embedings)

# 保存到本地
index_db.save_local("./data/faiss_db")
print("共构建向量：",index_db.index.ntotal)
print("维数：",index_db.index.d)
