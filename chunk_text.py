from pypdf import PdfReader

PDF_PATH = "test.pdf"
CHUNK_SIZE = 500      # 每个块大约多少字符
CHUNK_OVERLAP = 50    # 相邻块重叠多少字符，防止一句话被切断后语义丢失

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages_text = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages_text.append(text)
        else:
            print(f"[警告] 第 {i+1} 页没有提取到文字，可能是扫描页")
    return "\n".join(pages_text)

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    text = text.replace("\r\n", "\n")
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # 下一块前进 chunk_size - overlap，保证重叠
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return chunks

if __name__ == "__main__":
    full_text = extract_text(PDF_PATH)
    print(f"总字符数: {len(full_text)}")

    chunks = chunk_text(full_text)
    print(f"切块数量: {len(chunks)}")

    for i in range(min(2, len(chunks))):
        print(f"\n--- 第 {i} 块（长度 {len(chunks[i])}）---")
        print(chunks[i])