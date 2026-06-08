import chromadb
from core.embeddings import embed_text, embed_multiple

client = None
collection = None

def get_collection():
    global client, collection
    if collection is None:
        client = chromadb.PersistentClient(path="./chroma_db")
        collection = client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"}
        )
    return collection

def load_documents():
    col = get_collection()
    if col.count() > 0:
        print(f"Knowledge base already loaded with {col.count()} documents")
        return
    print("Loading knowledge base documents...")
    with open("knowledge_base/documents.txt", "r", encoding="utf-8") as f:
        content = f.read()
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    embeddings = embed_multiple(paragraphs)
    ids = [f"doc_{i}" for i in range(len(paragraphs))]
    col.add(
        documents=paragraphs,
        embeddings=embeddings,
        ids=ids
    )
    print(f"Loaded {len(paragraphs)} documents into knowledge base")

def search_knowledge_base(query, n_results=3):
    col = get_collection()
    query_embedding = embed_text(query)
    results = col.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    documents = results["documents"][0]
    return documents 
