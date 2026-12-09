"""Connect your existing RAG pipeline here.

Expected function:
    run_pipeline(question: str) -> dict
Return:
    {
      "answer": "generated answer",
      "contexts": ["retrieved chunk 1", "retrieved chunk 2"],
      "sources": ["document.pdf", "document2.pdf"]
    }

The default is a clearly marked demo stub so the evaluation harness can be tested.
"""
def run_pipeline(question: str) -> dict:
    return {
        "answer": "DEMO ONLY: replace run_pipeline() with your real RAG pipeline.",
        "contexts": [],
        "sources": []
    }
