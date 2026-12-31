from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = TextLoader(
    file_path="./data/故障排除.txt",   
    encoding="utf-8",
)
document = loader.load()
spliter = RecursiveCharacterTextSplitter(
    chunk_size = 800,#每个chunk的长度
    chunk_overlap = 100,#允许重叠的字符数
    #切分的规则，以什么结束的可以切
    separators= ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";"],
    length_function = len,#统计字符长度的依据函数
)
# 切分后的返回结果
splitter = spliter.split_documents(document)

print("切分后的块数：",len(splitter))

for i,d in enumerate(splitter):
  print(f"--- 第{i+1}块 ---\n{d.page_content}")
  print("metadata:",d.metadata)