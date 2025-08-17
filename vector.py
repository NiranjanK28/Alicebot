from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_community.document_loaders import DirectoryLoader
import os

loader = DirectoryLoader(
    path=".",                  # current directory
    glob="*.md",               # all .md files here
    loader_cls=UnstructuredMarkdownLoader
)

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, 
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

embeddings= OllamaEmbeddings(model="nomic-embed-text")

db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_location
    )
else:
    db = Chroma(
        embedding_function=embeddings,
        persist_directory=db_location
    )

retriever = db.as_retriever(search_kwargs={"k": 1})

