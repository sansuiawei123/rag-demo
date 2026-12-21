import os
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

sf_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)

TXT_PATH = "sgyy.txt"
MAX_CHAPTERS = 120
COLLECTION_NAME = "sanguo_docs_v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_SIZE = 16
MAX_RETRIES = 5

def read_txt(path):
    for enc in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read(), enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError("无法识别文件编码")

def clean_text(text):
    # 清洗 HTML 标签、全角空格、多余空白
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()

def cn_to_int(s):
    s = s.strip().replace("〇", "零")
    if s.isdigit():
        return int(s)

    digit = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

    # 第100回之后出现“一零一、一一九、一二零”这种按位写法
    if "百" not in s and "十" not in s and len(s) > 1:
        total = 0
        for ch in s:
            if ch in digit:
                total = total * 10 + digit[ch]
        return total

    total = 0

    if "百" in s:
        left, _, s = s.partition("百")
        total += (digit.get(left, 1) if left else 1) * 100

    if "十" in s:
        left, _, s = s.partition("十")
        total += (digit.get(left, 1) if left else 1) * 10

    for ch in s:
        if ch in digit:
            total += digit[ch]

    return total

def split_chapters(text):
    pattern = re.compile(r"(?m)^\s*第([一二三四五六七八九十百零〇\d]+)回\s*(.*)$")
    matches = list(pattern.finditer(text))
    chapters = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        raw_title = m.group(0).strip()
        num = cn_to_int(m.group(1))
        chapters.append({
            "chapter_num": num,
            "chapter_title": raw_title,
            "content": text[start:end]
        })
    return chapters

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    text = text.replace("\r\n", "\n")
    while start < len(text):
        end = start + size
        c = text[start:end].strip()
        if c:
            chunks.append(c)
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return chunks

def embed_batch(texts, batch_size=BATCH_SIZE):
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(MAX_RETRIES):
            try:
                resp = sf_client.embeddings.create(
                    model="BAAI/bge-m3",
                    input=batch
                )
                data = sorted(resp.data, key=lambda x: x.index)
                all_embs.extend([d.embedding for d in data])
                print(f"  已向量化 {min(i + batch_size, len(texts))}/{len(texts)}")
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"  批次失败（第{attempt+1}次）：{e}，{wait}s后重试")
                time.sleep(wait)
        else:
            raise RuntimeError("Embedding 多次重试仍失败，请检查余额/网络")
    return all_embs

if __name__ == "__main__":
    text, enc = read_txt(TXT_PATH)
    print("文件编码:", enc)
    print("总字符数:", len(text))

    chapters = split_chapters(text)
    print("识别到回目数:", len(chapters))
    target = chapters[:MAX_CHAPTERS]

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(COLLECTION_NAME)

    # 断点续传：读取已入库的 ids
    existing_ids = set(collection.get(include=[])["ids"])
    print(f"当前集合已有块数: {len(existing_ids)}")

    for c in target:
        cleaned = clean_text(c["content"])
        pieces = chunk_text(cleaned)

        new_docs, new_metas, new_ids = [], [], []
        for j, piece in enumerate(pieces):
            doc_id = f"sanguo_{c['chapter_num']}_{j}"
            if doc_id in existing_ids:
                continue
            doc = f"【{c['chapter_title']}】\n{piece}"
            new_docs.append(doc)
            new_metas.append({
                "chapter": c["chapter_num"],
                "chapter_title": c["chapter_title"],
                "source": "sanguo"
            })
            new_ids.append(doc_id)

        if not new_docs:
            print(f"第{c['chapter_num']}回已存在，跳过")
            continue

        print(f"\n第{c['chapter_num']}回：新增 {len(new_docs)} 块，开始向量化...")
        embeddings = embed_batch(new_docs)

        collection.add(
            documents=new_docs,
            embeddings=embeddings,
            metadatas=new_metas,
            ids=new_ids
        )
        existing_ids.update(new_ids)
        print(f"第{c['chapter_num']}回完成，当前集合总数: {collection.count()}")

    print("\n全部处理完成，集合总数:", collection.count())