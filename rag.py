from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma


def load_pdf(file_path):

    loader = PyPDFLoader(file_path)

    docs = loader.load()

    return docs 

def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=800,

        chunk_overlap=150

    )

    chunks = splitter.split_documents(documents)

    return chunks


def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(

        model_name="sentence-transformers/all-MiniLM-L6-v2"

    )

    return embeddings

def create_vector_store(chunks):

    embeddings = get_embedding_model()

    vector_db = Chroma.from_documents(

        documents=chunks,

        embedding=embeddings,

        persist_directory="chroma_db"

    )

    return vector_db

def load_vector_store():

    embeddings = get_embedding_model()

    vector_db = Chroma(

        persist_directory="chroma_db",

        embedding_function=embeddings

    )

    return vector_db

def retrieve_context(query):

    vector_db = load_vector_store()

    retriever = vector_db.as_retriever(

        search_type="similarity",

        search_kwargs={"k": 4}

    )

    documents = retriever.invoke(query)

    context = ""

    for doc in documents:

        context += doc.page_content

        context += "\n\n"

    return context