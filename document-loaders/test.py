
from langchain_docling.loader import DoclingLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=50,
    chunk_overlap=1
)


data = DoclingLoader("document-loaders/notes.txt")

docs = data.load()

chunks = splitter.split_documents(docs)


# print(docs[0].page_content)

for i in chunks:
    print(i.page_content)
    print("----------------------------------")
    print("----------------------------------")
