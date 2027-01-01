from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from collections import defaultdict
import json
from pathlib import Path
from langchain_core.documents import Document

# 单文件读取
""" loader = TextLoader(
    file_path="./data/选购指南.txt",
    encoding="utf-8"
) """

# 多文件读取
# 先记录这些规则，告诉加载器去哪里取文件、哪些文件要取、每个文件怎么加载
loader = DirectoryLoader(
  path="./data",
  glob="*.txt",
  loader_cls=TextLoader,# 对匹配到的每个文件，用 TextLoader 去读
  loader_kwargs={"encoding":"utf-8"}, # 传给 TextLoader 的额外参数
)
# 现在里面装着5个Document
# 遍历 ./data 下匹配 所有.txt 的文件，对每个文件调用一次 
# TextLoader(file_path, encoding="utf-8").load()
document = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 400,
    chunk_overlap = 80,
    separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";"],
    length_function = len
)
""" doc = splitter.split_documents(document)

print(len(doc))

for d in doc:
  print(d.page_content)
  print("来源：",d.metadata.get('source','未知'))
  print("字数：",len(d.page_content))
  print("开头：",d.page_content[:40].replace(chr(10),' '))
  print("--"*10)

print("文件数",len(document)) """

chunks = splitter.split_documents(document)

# 按来源分组，保持文件出现顺序
""" 
by_source = defaultdict(list)
for d in chunks:
    by_source[d.metadata["source"]].append(d) 
"""

by_source = defaultdict(list)
# 一个字典，键是来源，值是一个列表，里面存着很多块
#  "data\\故障排除.txt":[Document(块1), Document(块2), ..., Document(块49)],

for d in chunks:
    by_source[d.metadata["source"]].append(d)

print("总文件数：", len(by_source), "总块数：", len(chunks))
print("=" * 60)

# 存为json
""" 
for i,d in enumerate(chunks,start=1):
    d.metadata["chunk_id"] = i

    # Path(...).stem 得到 "故障排除"
    d.metadata["category"] = Path(d.metadata["source"]).stem
    by_source[d.metadata["source"]].append(d)

records = [
    {
        "text": d.page_content,
        "source": d.metadata["source"],
        "chunk_id": d.metadata["chunk_id"],
        "category": d.metadata["category"],
    }
    for d in chunks
]
with open("./data/chunks.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2) 
print("已写入块数：", len(records)) 
"""


# 读取json
""" with open("./data/chunks.json","r",encoding="utf-8") as f:
    record = json.load(f)

docs = [
    Document(
        page_content=r["text"],
        metadata={
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "category": r["category"],
        },
    )
    for r in record
]

print("总共：",len(docs), docs[0].metadata)
# {'source': './data/故障排除.txt', 'chunk_id': 23, 'category': '故障排除'}
 """

# 打印数据
""" dir_count = {}

for source, group in by_source.items():
    # source是排好的文件地址，键
    # group是source里面一个个的块，值
    print(f"{source}有{len(group)}块")

    for i,d in enumerate(group[-3:],start=len(group)-2):
        text = d.page_content
        #print(text[:40].replace('\n',' '))
        # print(f"  第{i}块 | 字数 {len(text)} | 开头：{text[:40].replace(chr(10), ' ')}...")

    # 算每块平均长度    
    count = 0    
    for d in group:
        text = d.page_content
        count += len(text)
    result = count//len(group)
    dir_count[source]= result
for k,v in dir_count.items():
    print(k,"平均每块长度约为:",v)
 """