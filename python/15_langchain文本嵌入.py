from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_deepseek import ChatDeepSeek
#from langchain_community.vectorstores import FAISS
import numpy as np
embed = HuggingFaceEmbeddings(
  model_name = "BAAI/bge-small-zh-v1.5"
)

list = ["我喜欢你","我饿了","我讨厌你","我恨你","我爱你"]

# 得到嵌套list，5个句子对应的512个向量列表
""" result = [
    [0.0469, 0.0125, ..., -0.0732],   # 第 1 句「我喜欢你」的向量，512 个数
    [-0.0082, -0.0741, ..., 0.0222],  # 第 2 句「我饿了」的向量，512 个数
    [...],                            # 第 3 句
] """
result = embed.embed_documents(list)

# 得到一个向量v
v = np.array(result)
print("形状：",v.shape)


print("模：",np.linalg.norm(v,axis=1))
# v是（5,512）,v.T是转置后的(512,5)，结果为(5,5),
# round(num,3)是保留三位小数
print("相似度矩阵：\n",np.round(v @ v.T, 3))
