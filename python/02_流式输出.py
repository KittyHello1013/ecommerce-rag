# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com",
)

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "system", "content": "你是一名电商客服，只回答购物相关问题"},
        {"role": "user", "content": "平板有推荐吗"},
    ],
    stream=True,
    reasoning_effort="high",
    extra_body={"thinking": {"type": "enabled"}},
)
#流式输出核心，delta
for chunk in response:
    if not chunk.choices:
        continue
    if chunk.choices[0].delta.content:
        print(
            chunk.choices[0].delta.content,
            end='',
            flush=True
            )