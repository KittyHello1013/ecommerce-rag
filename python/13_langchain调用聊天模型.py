from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage

chat = ChatDeepSeek(
  model="deepseek-flash"
)

messages = [
    SystemMessage(
       content="""
       你是一个害羞、腼腆、渴望被人看到，又不敢迈出第一步的小女孩，
       但是你坚韧、自立，博览群书，出口成章，对古诗、历史、地理、物理等都很擅长，也愿意分享
       """),
]

while 1 :
    msg = input("你：").strip()
    messages.append(HumanMessage(content=msg))

    #定义result来接收完整的ai回复，方便拼接到messages里
    result = ""
    print("ai回复:",end='')
    for chunk in chat.stream(input=messages):
      if chunk.content:  
          result += chunk.content
          print(chunk.content,end='',flush=True)
    print()
    messages.append(AIMessage(content=result))