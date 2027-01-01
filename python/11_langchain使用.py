#导包
from langchain_deepseek import ChatDeepSeek
# 本地ollama模型
from langchain_ollama import OllamaLLM

# langchain 相对于官方的调用就比较简洁，只需要设定模型名称和发送的消息即可

# 模型参数设置，模型类型，api(会先去读环境变量），思考程度等
model = ChatDeepSeek(
    model="deepseek-flash",    
)
# 用invoke就可以进行访问，返回一个json格式，包括content、additional_kwargs
# response_metadata等存到msg中

msg = model.invoke(input="你是谁？")

#打印结果
print(msg.content)