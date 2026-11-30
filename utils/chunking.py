from langchain_text_splitters import RecursiveCharacterTextSplitter
#RecursiveCharacterTextSplitter recursively tries larger text boundaries first (paragraphs → sentences → words → characters) 
# so chunks preserve meaning instead of being cut blindly at the chunk size.
def create_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )

    chunks = splitter.split_text(text)

    return chunks