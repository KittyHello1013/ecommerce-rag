#导包
from langchain_deepseek import ChatDeepSeek
from langchain_ollama import OllamaLLM
# 模型参数设置，模型类型，api，思考程度等
model = ChatDeepSeek(
    model="deepseek-flash",    
)
# 用stream就可以进行访问，与invoke对比，
# 返回一个json格式，包括content、additional_kwargs
# response_metadata等存到msg中

msg = model.stream(input="你是谁？")

#打印结果
for chunk in msg:
    print(chunk.content,end='',flush=True)
