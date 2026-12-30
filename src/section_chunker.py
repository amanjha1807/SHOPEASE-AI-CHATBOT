
from langchain_text_splitters import MarkdownHeaderTextSplitter
from src.loader import load_documents




def split_by_sections(documents):

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3")
    ] 

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    section_documents = []

    for document in documents:

        sections = markdown_splitter.split_text(
            document.page_content
        )

        for section in sections:

            section.metadata["source"] = document.metadata["source"]

            section_documents.append(section)

    return section_documents


if __name__ == "__main__":

    docs = load_documents(
        "knowledge_base/ShopEase_Customer_Support_Knowledge_Base.md"
    )

    sections = split_by_sections(docs)

    print("Total sections:", len(sections))

    for i, section in enumerate(sections[:5], start=1):

        print(f"\nSECTION {i}")
        print("Metadata:", section.metadata)
        print("Content:", section.page_content[:500])
