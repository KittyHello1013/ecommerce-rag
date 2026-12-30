from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_deepseek import ChatDeepSeek
#from langchain_community.vectorstores import FAISS
import numpy as np
embed = HuggingFaceEmbeddings(
  model_name = "BAAI/bge-small-zh-v1.5"
)

list = ["我喜欢你","我饿了","我讨厌你","我恨你","我爱你"]

result = embed.embed_documents(list)
v = np.array(result)
print("形状：",v.shape)
print("模：",np.linalg.norm(v,axis=1))
print("相似度矩阵：\n",np.round(v @ v.T, 3))
