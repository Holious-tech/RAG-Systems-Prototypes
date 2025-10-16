class ContextManager:
    def __init__(self, max_context_length=500):
        self.context = []
        self.max_length = max_context_length

    def add_context(self, text):
        self.context.append(text)
        if len(' '.join(self.context)) > self.max_length:
            self.context.pop(0)  # Remove oldest

    def get_context(self):
        return ' '.join(self.context)

# Demo
if __name__ == "__main__":
    cm = ContextManager()
    cm.add_context("User: What is RAG?")
    cm.add_context("Assistant: It's Retrieval-Augmented Generation.")
    print(cm.get_context())
