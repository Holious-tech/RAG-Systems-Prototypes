import unittest
from embeddings import VectorEmbeddings

class TestEmbeddings(unittest.TestCase):
    def test_add_and_search(self):
        emb = VectorEmbeddings()
        idx = emb.add_document("Test document")
        results = emb.search("Test")
        self.assertIn("Test document", results)

if __name__ == "__main__":
    unittest.main()
