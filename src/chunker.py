
from langchain_text_splitters import MarkdownTextSplitter
from src.loader import load_documents


def split_documents(documents):

    splitter = MarkdownTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    file_path = "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"

    docs = load_documents(file_path)

    chunks = split_documents(docs)
    
    lengths = [len(chunk.page_content) for chunk in chunks]

    print("\nChunk statistics:")
    print("Total chunks:", len(chunks))
    print("Average chunk length:", sum(lengths) / len(lengths))
    print("Largest chunk:", max(lengths))
    print("Smallest chunk:", min(lengths))

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:5]):

        print(f"\n----- CHUNK {i+1} -----")

        print("Content:")
        print(chunk.page_content)

        print("\nMetadata:")
        print(chunk.metadata)

        print("\nLength:", len(chunk.page_content)) 

