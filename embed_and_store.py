import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

from chunk_text import extract_text, chunk_text

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# 1. 读 PDF 并切块
full_text = extract_text("test.pdf")
chunks = chunk_text(full_text)
print(f"切出 {len(chunks)} 块")

# 2. 用硅基流动把每个块转成向量
sf_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)

def get_embedding(text):
    resp = sf_client.embeddings.create(
        model="BAAI/bge-m3",
        input=text
    )
    return resp.data[0].embedding

embeddings = []
for i, c in enumerate(chunks):
    print(f"正在向量化第 {i} 块...")
    embeddings.append(get_embedding(c))

print("向量维度：", len(embeddings[0]))

# 3. 存进 ChromaDB（显式传 embeddings，避免它去下载默认模型）
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="my_docs")

collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("入库完成，当前集合数量：", collection.count())