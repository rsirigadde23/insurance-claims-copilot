from utils.embeddings import load_model

def retrieve_chunks(collection,query):
    model = load_model()
    
    query_embedding = model.encode(query).tolist()
    
    results = collection.query(query_embeddings = [query_embedding],n_results = 3)
    
    return results