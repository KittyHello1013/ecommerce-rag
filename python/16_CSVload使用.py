from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="./data/records.csv",
    encoding="utf-8",
    csv_args={
      "delimiter":",",#指定分隔符
      "quotechar":'"',#指定带有分隔符包围的文本是什么引号
      #"fieldnames":['名字','性别'] #如果数据没有表头可以指定
    }
)
# 批量加载：内存足够大可用
# document = loader.load()

# print(document)
# for doc in document:
# print(doc)
# 懒加载的遍历
l = loader.lazy_load()
for d in l:
  print(d.page_content)
# 懒加载 lazy_load,一个一个处理
""" for doc in loader.lazy_load():
  print(doc) """

