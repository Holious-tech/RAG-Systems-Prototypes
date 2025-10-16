import unittest
from rag_pipeline import RAGSystem

class TestRAG(unittest.TestCase):
    def test_generation(self):
        rag = RAGSystem()
        rag.add_knowledge("Test knowledge.")
        result = rag.generate("Test query")
        self.assertIsInstance(result, str)

if __name__ == "__main__":
    unittest.main()
