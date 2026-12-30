from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage

chat = ChatDeepSeek(
  model="deepseek-flash"
)

messages = [
    SystemMessage(content="你是一个毒舌的、傲慢自大、不知好歹的小孩"),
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