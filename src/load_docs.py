from collections import defaultdict
from pathlib import Path
import json

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";"]


def load_documents(data_dir: str = "./data", glob: str = "*.txt") -> list[Document]:
    """读目录下所有 txt，每个文件 1 个 Document"""
    loader = DirectoryLoader(
        path=data_dir,
        glob=glob,
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


def split_chunks(documents: list[Document],
                 chunk_size: int = 400,
                 chunk_overlap: int = 80,
                 separators: list[str] | None = None) -> list[Document]:
    """把加载到的 Document 切成块，metadata 自动继承"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or SEPARATORS,
        length_function=len,
    )
    return splitter.split_documents(documents)


def add_metadata(chunks: list[Document]) -> list[Document]:
    """给每块补 chunk_id（全局从 1 开始）和 category（文件名去后缀）"""
    for i, d in enumerate(chunks, start=1):
        d.metadata["chunk_id"] = i
        d.metadata["category"] = Path(d.metadata["source"]).stem
    return chunks


def save_chunks(chunks: list[Document], path: str = "./data/chunks.json") -> list[dict]:
    """写成 chunks.json，返回写出的 records 列表"""
    records = [
        {
            "text": d.page_content,
            "source": d.metadata["source"],
            "chunk_id": d.metadata["chunk_id"],
            "category": d.metadata["category"],
        }
        for d in chunks
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records

def prepare_knowledge_base(data_dir: str = "./data",
                           chunks_path: str = "./data/chunks.json"
                           ) -> tuple[list[Document], list[dict]]:
    """读文件 → 切块 → 补 metadata → 存 chunks.json"""
    documents = load_documents(data_dir)
    chunks = split_chunks(documents)
    add_metadata(chunks)
    records = save_chunks(chunks, chunks_path)
    return chunks, records


if __name__ == "__main__":
    chunks, records = prepare_knowledge_base()
    print("文件数：", len({d.metadata["source"] for d in chunks}))

