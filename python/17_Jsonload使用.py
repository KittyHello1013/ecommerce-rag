from langchain_community.document_loaders import JSONLoader

loder = JSONLoader(
    file_path="./data/all_shuffled_words.json",
    # 抽取语法：
        # .word表示从根抽取，[]表示数组中每个字典都抽取到
        # .[].name 表示每个字典的name都抽取到
    jq_schema=".words[:50][] | \"\\(.word): \\(.meaning)\"",
    # json_lines = True 告知josnloder 每一行是一个json   
)
i = 0
for doc in loder.lazy_load():
  print(f"第{i+1}个：",end='')
  i += 1
  print(doc.page_content)