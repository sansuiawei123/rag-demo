import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载本地 .env 里的密钥
load_dotenv()

# 2. 创建客户端（DeepSeek 兼容 OpenAI 接口格式）
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 3. 发起第一次对话请求
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "user", "content": "用一句话解释什么是大语言模型"}
    ]
)

# 4. 打印回答和本次 Token 消耗
print("AI回答：", response.choices[0].message.content)
print("本次消耗Token：", response.usage.total_tokens)