
from langchain_huggingface import HuggingFaceEmbeddings
from src.loader import load_documents
from src.chunker import split_documents


# Step 1: Load the embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


if __name__ == "__main__":

    # Step 2: Load documents
    docs = load_documents(
        "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"
    )

    # Step 3: Create chunks
    chunks = split_documents(docs)

    # Step 4: Convert one chunk into a vector
    vector = embedding_model.embed_query(
        chunks[0].page_content
    )

    print("Embedding dimensions:", len(vector))
    print("First 10 values:", vector[:10])
