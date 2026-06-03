import os
import pandas as pd
import logging
import re

from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv  
from uuid import uuid4

load_dotenv()
logging.basicConfig(level=logging.INFO)
logging.info("Initializing Qdrant Client...")
qdrant_client = QdrantClient(url = os.getenv("QDRANT_URL"), api_key = os.getenv("QDRANT_API_KEY"))
logging.info("Initializing OpenAI Embedding...")
embeddings = OpenAIEmbeddings(model = os.getenv("EMBEDDINGS_MODEL"), openai_api_key = os.getenv("OPENAI_API_KEY"))
logging.info("Setup completed successfully")      

def clean_text(text: str) -> str:
    text = str(text)
    text = text.strip()
    text = re.sub(r"\r\n|\r|\n+", "\n", text)
    text = re.sub(r"\t+", " ", text)
    text = re.sub(r" +", " ", text)
    text = text.lower()
    return text

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 50,
    separators = ["\n\n", "\n", " ", ""]
)

def semantic_recursive_split(text: str, threshold: float = 0.75) -> list[str]:
    text = text.strip()
    if len(text.split()) < 100:
        return [text]
    chunks = text_splitter.split_text(text)
    if not chunks:
        return []
    chunk_embeddings = embeddings.embed_documents(chunks)
    final_chunks = []
    current_chunk = [chunks[0]]
    for i in range(1, len(chunks)):
        sim = cosine_similarity([chunk_embeddings[i-1]], [chunk_embeddings[i]])[0][0]
        if sim >= threshold:
            current_chunk.append(chunks[i])
        else:
            final_chunks.append(" ".join(current_chunk))
            current_chunk = [chunks[i]]
    if current_chunk:
        final_chunks.append(" ".join(current_chunk))
    return final_chunks

def load_data(
        excel_path: str,
        per_category: int = 25
) -> list[Document]:
    logging.info(f"Load dataset from {excel_path} with per_category={per_category}...")

    df = pd.read_excel(excel_path)
    categories = df['Category'].dropna().unique()
    logging.info(f"Found categories: {categories}")

    documents = []
    for cat in categories:
        df_cat = df[df['Category'] == cat].head(per_category)
        total_chunks_cat = 0
        for idx, row in df_cat.iterrows():
            content = str(row.get("Resume_str", "")).strip()
            if not content:
                continue

            clean_content = clean_text(content)
            chunks = semantic_recursive_split(clean_content, threshold = 0.75)
            total_chunks_cat += len(chunks)
            logging.info(f"Resume index {idx} (Category: {cat}) split into {len(chunks)} chunks")

            for chunk_idx, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "category": cat,
                            "row_index": idx,
                            "chunk_index": chunk_idx,
                            "source": excel_path
                        }
                    )
                )
        logging.info(f"Total chunks for category '{cat}': {total_chunks_cat}")
    logging.info(f"Loaded {len(documents)} cleaned & chunked documents.")
    return documents

def setup_collection():
    collection_name = os.getenv("QDRANT_COLLECTION_NAME")
    if not collection_name:
        raise ValueError("QDRANT_COLLECTION_NAME not set in environment variables")
    
    collections = qdrant_client.get_collections().collections
    collection_names = [col.name for col in collections]

    if collection_name not in collection_names:
        logging.info(f"Creating collection {collection_name}...")
        qdrant_client.create_collection(collection_name,
        vectors_config=VectorParams(size = 1536, distance = Distance.COSINE))
        logging.info("Collection created successfully")
    else:
        logging.info(f"Collection {collection_name} already exists  ")

def main():
    setup_collection()
    documents = load_data("data/Resume.xlsx", per_category = 25)
    uuids = [str(uuid4()) for _ in range(len(documents))]
    logging.info(f"Adding {len(documents)} documents to Vector Store...")
    vector_store = QdrantVectorStore(
        client = qdrant_client,
        collection_name = os.getenv("QDRANT_COLLECTION_NAME"),
        embedding = embeddings
    )
    vector_store.add_documents(documents = documents, ids = uuids)
    logging.info("Documents added successfully")

if __name__ == "__main__":
    main()