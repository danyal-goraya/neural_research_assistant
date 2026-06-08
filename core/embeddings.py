from sentence_transformers import SentenceTransformer

model = None

def get_embedding_model():
    global model
    if model is None:
        print("Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding model loaded")
    return model

def embed_text(text):
    embedding_model = get_embedding_model()
    embedding = embedding_model.encode(text)
    return embedding.tolist()

def embed_multiple(texts):
    embedding_model = get_embedding_model()
    embeddings = embedding_model.encode(texts)
    return embeddings.tolist()