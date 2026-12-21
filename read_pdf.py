from pypdf import PdfReader

reader = PdfReader("test.pdf")
print("总页数：", len(reader.pages))

# 只读第一页前 500 字，先看能不能出字
first_page_text = reader.pages[0].extract_text()
print("第一页前500字：")
print(first_page_text[:500])