from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(
  model="deepseek-flash"
)

# 只能识别 system ， ai ，human
# 可以不用调用类，是动态的，会自己转对应的类
# 好处：避免导包，写法简单，支持变量占位，查天气时传 地址

messages = [
    ("system","你是一个话少的助手"),
    ("human","你是谁"),
    ("ai","助手"),
    ("human","会做什么")
]

res = model.stream(input=messages)

for chunk in res :
    print(chunk.content,end='',flush=True)