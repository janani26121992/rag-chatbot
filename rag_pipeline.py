from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =========================
# Load and clean PDF
# =========================

def load_pdf():

    loader = PyPDFLoader("data/sketching.pdf")

    docs = loader.load()

    clean_docs = []

    for doc in docs:

        text = doc.page_content

        # remove line breaks
        text = text.replace("\n", " ")

        # remove dotted patterns
        text = text.replace(". . .", " ")

        # remove extra spaces
        text = " ".join(text.split())

        # skip contents/index pages
        if "Contents" in text:
            continue

        if "Introduction" in text and "overview" in text:
            continue

        # skip short pages
        if len(text) < 150:
            continue

        # fix broken words
        text = text.replace("Sketc h", "Sketch")
        text = text.replace("sync hronous", "synchronous")
        text = text.replace("dra w", "draw")

        doc.page_content = text

        clean_docs.append(doc)

    return clean_docs


# =========================
# Create vector database
# =========================

def create_vectorstore(split_documents):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        split_documents,
        embeddings
    )

    return vectorstore

# =========================
# Split documents
# =========================

def split_docs(docs):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    split_documents = splitter.split_documents(docs)

    return split_documents
# =========================
# Main QA Function
# =========================

def get_answer(query):

    # Load PDF
    docs = load_pdf()

    # Split docs
    split_documents = split_docs(docs)

    # Create vector DB
    vectorstore = create_vectorstore(split_documents)

    # Retrieve relevant chunks
    relevant_docs = vectorstore.similarity_search(query, k=2)

    # Build answer
    answer = ""

    for doc in relevant_docs:

        text = doc.page_content

        # remove repeated spaces
        text = " ".join(text.split())

        answer += text + "\n\n"

    return answer