
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.loader import load_documents 
from src.chunker import split_documents 

# 1. Initialize embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if __name__ == "__main__":

    # 2. Load knowledge base
    docs = load_documents(
        "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"
    )

    # 3. Split into chunks
    chunks = split_documents(docs)

    print("Total chunks:", len(chunks))

    # 4. Create ChromaDB vector store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="shopease_support",
        persist_directory="./chroma_db"
    )

    print("Successfully stored documents in ChromaDB!")

    # 5. Test similarity search
    query = "What is the return policy?"

    results = vector_store.similarity_search(
        query,
        k=3
    )

    print("\nRelevant results:")

    for i, result in enumerate(results):

        print(f"\nResult {i+1}:")
        print(result.page_content)
        print("Metadata:", result.metadata)