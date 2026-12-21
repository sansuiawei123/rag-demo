import chromadb
#删除向量库
client = chromadb.PersistentClient(path="./chroma_db")
try:
    client.delete_collection("sanguo_docs_v2")
    print("已删除 sanguo_docs_v2")
except Exception as e:
    print("删除失败：", e)