from embeddings import VectorEmbeddings

class SemanticSearch:
    def __init__(self, embeddings: VectorEmbeddings):
        self.embeddings = embeddings

    def search_documents(self, query, top_k=5):
        return self.embeddings.search(query, top_k)

# Demo
if __name__ == "__main__":
    emb = VectorEmbeddings()
    emb.add_document("RAG enhances language models.")
    search = SemanticSearch(emb)
    print(search.search_documents("Enhance models"))
