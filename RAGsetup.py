from pinecone import Pinecone
from dotenv import load_dotenv
import os
import time
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

pc = Pinecone(api_key=os.getenv('PINECONE_API'))

def upload(fileName, indexName, hostURL):

    index = pc.Index(host=hostURL)
    if not pc.has_index(indexName):
        print(f"Creating index: {indexName}")
        pc.create_index_for_model(
            name=indexName,
            cloud="aws",
            region="us-east-1",
            embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": "chunk_text"}
            }
        )

    with open(fileName, "r", encoding="utf-8") as file:
        textContent = file.read()
    
    textSplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = textSplitter.split_text(textContent)

    records = []
    for i, chunk in enumerate(chunks):
        record = {
            "_id": f"chunk_{i}",
            "chunk_text": chunk,
            "category": "information"
        }
        records.append(record)
        
    batchSize = 96
    for i in range(0, len(records), batchSize):
        batch = records[i:i + batchSize]
        index.upsert_records("namespace1", batch)
    
    time.sleep(5)
    
    stats = index.describe_index_stats()
    print(f"\nIndex Statistics:")
    print(stats)

upload(
    fileName="documents.txt",
    indexName="documents",
    hostURL=os.getenv('PINECONE_URL_HOST'),
)