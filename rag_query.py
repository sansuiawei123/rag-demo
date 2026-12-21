import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# 硅基流动：负责把问题向量化
sf_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)

# DeepSeek：负责生成回答
ds_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

def embed_query(text):
    resp = sf_client.embeddings.create(
        model="BAAI/bge-m3",
        input=text
    )
    return resp.data[0].embedding

def main():
    question = "邓州的湍河以前是什么样的？"
    print("用户问题：", question)

    # 1. 问题向量化
    query_embedding = embed_query(question)

    # 2. 检索最相关的知识块
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(name="my_docs")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1
    )

    retrieved_docs = results["documents"][0]
    print("\n检索到的知识块：")
    for i, doc in enumerate(retrieved_docs):
        print(f"--- 块 {i} ---")
        print(doc)

    # 3. 拼进 Prompt 交给 DeepSeek
    context = "\n\n".join(retrieved_docs)
    prompt = f"""请根据以下资料回答问题。如果资料中没有答案，就说“资料中没有相关信息”。

资料：
{context}

问题：{question}
"""

    response = ds_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAI回答：")
    print(response.choices[0].message.content)
    print("\n本次消耗Token：", response.usage.total_tokens)

if __name__ == "__main__":
    main()