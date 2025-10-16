from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from embeddings import VectorEmbeddings
from semantic_search import SemanticSearch
from context_management import ContextManager

class RAGSystem:
    def __init__(self):
        self.embeddings = VectorEmbeddings()
        self.search = SemanticSearch(self.embeddings)
        self.context = ContextManager()
        self.llm = HuggingFacePipeline.from_model_id(
            model_id="gpt2", task="text-generation"
        )  # Simplified; use real model in production

    def add_knowledge(self, doc):
        self.embeddings.add_document(doc)
        self.context.add_context(doc)

    def generate(self, query):
        relevant_docs = self.search.search_documents(query)
        context = ' '.join(relevant_docs) + ' ' + self.context.get_context()
        prompt = f"Context: {context}\nQuery: {query}\nAnswer:"
        return self.llm(prompt)

# Demo
if __name__ == "__main__":
    rag = RAGSystem()
    rag.add_knowledge("RAG combines retrieval and generation for better answers.")
    print(rag.generate("What is RAG?"))
