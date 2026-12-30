
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.loader import load_documents
from src.section_chunker import split_by_sections


# 1. Initialize embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


if __name__ == "__main__":

    # 2. Load original knowledge base
    docs = load_documents(
        "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"
    )

    # 3. Create improved chunks
    chunks = split_by_sections(docs)

    print("Total improved chunks:", len(chunks))

    # 4. Create a new ChromaDB collection
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="shopease_support_v2",
        persist_directory="./chroma_db"
    )

    print("Successfully created improved ChromaDB!")

    # 5. Test retrieval
    query = "What is the return policy of ShopEase?"

    results = vector_store.similarity_search(query, k=3)

    print("\nRetrieved results:")

    for i, doc in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Metadata:", doc.metadata)
        print("Content:", doc.page_content[:500])
