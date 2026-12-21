import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

sf_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)
ds_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

def embed_query(text):
    resp = sf_client.embeddings.create(model="BAAI/bge-m3", input=text)
    return resp.data[0].embedding

def ask(question, n_results=3):
    print("\n" + "=" * 60)
    print("问题：", question)

    q_emb = embed_query(question)
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(name="sanguo_docs_v2")

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=n_results
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    print("\n检索命中：")
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        print(f"--- 命中 {i} | 第{meta['chapter']}回 | {meta['chapter_title']} ---")
        print(doc[:160].replace("\n", " "), "...")

    context = "\n\n".join(
        f"【第{m['chapter']}回 {m['chapter_title']}】\n{d}"
        for d, m in zip(docs, metas)
    )

    prompt = f"""请根据以下《三国演义》资料回答问题。如果资料中没有答案，就说“资料中没有相关信息”。

资料：
{context}

问题：{question}
"""

    resp = ds_client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAI回答：")
    print(resp.choices[0].message.content)
    print("\nToken消耗：", resp.usage.total_tokens)

if __name__ == "__main__":
    questions = [
        "桃园结义的三个人是谁？",
        "谁怒鞭督邮？",
        "曹操献刀想刺杀谁？",
        "三英战吕布发生在第几回？三英是谁？",
        "第五回主要讲了什么？",
        "玄德是谁？",
    ]
    for q in questions:
        ask(q, n_results=3)