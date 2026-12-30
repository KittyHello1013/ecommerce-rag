# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com",
)
result = []
messages = [
    {"role": "system", "content": "你是一名电商客服，只回答购物相关问题"},
]
while 1:
    que = input("我：").strip()
    messages.append({"role":"user","content":que})
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        stream=True,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
      )
    print("客服:",end='',flush=True)
    answer = ""
    #流式输出核心，delta
    for chunk in response:
        if chunk.choices[0].delta.content:
            answer += chunk.choices[0].delta.content
            print(
                chunk.choices[0].delta.content,
                end='',
                flush=True
                )
    print()
    messages.append({"role":"assistant","content":answer})

