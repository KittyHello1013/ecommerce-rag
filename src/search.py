# 查询脚本
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

_vector_store = None
_embeddings = None

def get_vector_store(index_dir="./data/faiss_db", model_name="BAAI/bge-small-zh-v1.5"):
    """首次调用时加载模型和索引，之后复用同一个对象"""
    global _vector_store, _embeddings
    if _vector_store is None:
      _embeddings = HuggingFaceEmbeddings(model_name=model_name)
      _vector_store = FAISS.load_local(
        index_dir,
        _embeddings,
        allow_dangerous_deserialization=True
      )
    return _vector_store

def search(query: str,k: int = 4,vector_store = None):
    """带分数检索，返回 doc / 距离 / 余弦 / 来源 / 类别 / 块号"""
    vs = vector_store or get_vector_store()
    hits = vs.similarity_search_with_score(query, k=k)
    return [
        {
            "doc": doc,
            "score": float(score),
            "cosine": float(1 - score / 2),
            "source": doc.metadata.get("source", "未知"),
            "category": doc.metadata.get("category", "未知"),
            "chunk_id": doc.metadata.get("chunk_id"),
        }
        for doc, score in hits
    ] 

if __name__ == "__main__":
    while True:
        q = input("请输入问题（q退出）：").strip()
        if q in ("", "q"):
            break
        for r in search(q, k=4):
            print(f"余弦：{r['cosine']:.3f} | 类别：{r['category']} | 块号：{r['chunk_id']}")
            print(r["doc"].page_content[:60])
            print("-" * 40)




