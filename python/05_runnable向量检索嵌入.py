from langchain_deepseek import ChatDeepSeek
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage,AIMessage


model = ChatDeepSeek(
  model="deepseek-flash"
)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 提示词，用placeholder占位注入历史消息
prompt = ChatPromptTemplate.from_messages(
  [
    ("system","以我提供的参考资料进行回答,参考资料{context}"),
    
    # 动态注入回话
    MessagesPlaceholder("history"),

    ("user","用户提问{input}"),
  ]
)

history = []

vector_store = FAISS.load_local(
  "./data/faiss_db",
  embeddings,
  allow_dangerous_deserialization=True
)

# 中间量存储对象
retriever = vector_store.as_retriever(search_kwargs={"k":2})

def format_func(doc:list[Document]):
  if not doc:
    return "无参考资料"
  formatted_str = ""
  for d in doc:
    formatted_str+=d.page_content
  return formatted_str

# 链条里面：第一个进行信息获取，当invoke传入参数时， 其实只给retriever的
# 第一个字典先拿到，RunnablePassthrough也会自己额外拿到一份作为input，
# 后面要传给prompt
# 而retriever也会拿到一份去给检索使用最后返回给prompt
chain = (
  {"input":RunnablePassthrough(),
   "context":retriever | format_func,
   "history":lambda _: history
   } 
   | prompt 
   | model 
   | StrOutputParser())

while 1 :
  input_user = input("请输入问题：").strip()
  res = chain.invoke(input_user)
  print("ai回复：",res)
  # 进行消息注入
  history.append(HumanMessage(content=input_user))
  history.append(AIMessage(content=res))
  # 只看最后三轮，减少token用量
  history[:]=history[-6:]


