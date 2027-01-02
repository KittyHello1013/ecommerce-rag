from langchain_deepseek import ChatDeepSeek
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

model = ChatDeepSeek(
  model="deepseek-flash"
)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
prompt = ChatPromptTemplate.from_messages(
  [
    ("system","以我提供的参考资料进行回答,参考资料{context}"),
    ("user","用户提问{input}")
  ]
)

vector_store = FAISS.load_local(
  "./data/faiss_db",
  embeddings,
  allow_dangerous_deserialization=True
)

input_user = input("请输入问题：").strip()

result = vector_store.similarity_search(
  input_user,
  k=3
)

context='['
for doc in result:
  context+=doc.page_content
context+=']'

# 检查参考文档是否符合要求
def check_context(prompt):
  print(prompt.to_string())
  print("-"*20)
  return prompt

# | 管道，将上一步的输出作为下一步的输入，按照链从左向右执行
# StrOutputParser取出模型返回的数据，直接拿到.content输出字符串
chain = prompt |check_context| model | StrOutputParser()
# 传进去的input和context键值要和上面的prompt一致，否则会报KeyError
answer = chain.invoke({"input":input_user,"context":context})

print(answer)

