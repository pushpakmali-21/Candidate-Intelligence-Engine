"""Skill synonym graph for taxonomy-expanded matching."""

SKILL_GRAPH = {
    "retrieval": [
        "search", "information retrieval", "recommendation system",
        "candidate matching", "ranking system", "elasticsearch",
        "solr", "opensearch", "bm25", "hybrid search", "dense retrieval",
    ],
    "vector_db": [
        "pinecone", "weaviate", "qdrant", "faiss", "milvus",
        "chroma", "pgvector", "annoy", "vector database", "vector store",
    ],
    "embeddings": [
        "sentence-transformers", "e5", "bge", "openai embeddings",
        "word2vec", "fasttext", "bi-encoder", "text embeddings",
        "sentence embeddings",
    ],
    "machine_learning": [
        "ml", "deep learning", "neural networks", "sklearn",
        "scikit-learn", "xgboost", "lightgbm", "learning to rank",
        "gradient boosting",
    ],
    "nlp": [
        "natural language processing", "text classification",
        "named entity recognition", "transformers", "bert", "llm",
        "language model", "fine-tuning", "rag",
    ],
    "evaluation": [
        "ndcg", "mrr", "map", "precision", "recall", "a/b testing",
        "offline evaluation", "online evaluation", "ranking metrics",
    ],
}


def expand_skill(skill_name: str) -> set[str]:
    """Return skill plus all synonyms from the taxonomy."""
    skill_name = skill_name.lower()
    synonyms = {skill_name}
    for canonical, aliases in SKILL_GRAPH.items():
        if skill_name == canonical or skill_name in aliases:
            synonyms.add(canonical)
            synonyms.update(aliases)
    return synonyms
