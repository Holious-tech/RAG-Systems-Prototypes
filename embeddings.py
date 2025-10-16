from transformers import AutoTokenizer, AutoModel
import torch
import faiss
import numpy as np

class VectorEmbeddings:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.index = faiss.IndexFlatL2(384)
        self.documents = []

    def embed_text(self, text):
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            embeddings = self.model(**inputs).last_hidden_state.mean(dim=1)
        return embeddings.numpy()

    def add_document(self, doc):
        embedding = self.embed_text(doc)
        self.index.add(embedding)
        self.documents.append(doc)
        return len(self.documents) - 1

    def search(self, query, top_k=5):
        query_embedding = self.embed_text(query)
        distances, indices = self.index.search(query_embedding, top_k)
        return [self.documents[i] for i in indices[0] if i != -1]

# Demo
if __name__ == "__main__":
    emb = VectorEmbeddings()
    emb.add_document("AI is transforming industries.")
    results = emb.search("What about AI?")
    print(results)
