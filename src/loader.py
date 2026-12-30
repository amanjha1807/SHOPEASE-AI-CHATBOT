
from langchain_community.document_loaders import TextLoader

def load_documents(file_path):

    loader = TextLoader(
        file_path,
        encoding="utf-8"
    ) 

    documents = loader.load()

    return documents

if __name__ == "__main__":
    file_path = "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"

    docs = load_documents(file_path)

    print("Number of documents:", len(docs))
    print("Content length:", len(docs[0].page_content))
    print("First 1000 characters:")
    print(repr(docs[0].page_content[:1000]))
    print("Metadata:", docs[0].metadata)