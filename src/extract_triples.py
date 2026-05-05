"""Extract triples from corpus using LLM - with caching."""
import os
import json
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.crawl_wikipedia import load_corpus, flatten_corpus
from src.extraction.llm_extractor import LLMExtractor


TRIPLES_PATH = "data/triples/extracted_triples.json"


def extract_and_save_triples(num_docs=50, force_re_extract=False):
    """Extract triples from corpus with caching.

    Args:
        num_docs: Number of documents to process
        force_re_extract: If True, re-extract even if cached file exists
    """
    # Check if cached triples exist
    if not force_re_extract and os.path.exists(TRIPLES_PATH):
        print(f"Loading cached triples from {TRIPLES_PATH}")
        with open(TRIPLES_PATH, "r") as f:
            data = json.load(f)
        print(f"  Loaded {len(data['triples'])} unique triples from cache")
        return data["triples"], data.get("stats", {})

    print("=" * 60)
    print("EXTRACTING TRIPLES WITH LLM")
    print("=" * 60)

    # Load corpus
    print("\n1. Loading corpus...")
    corpus = load_corpus("data/wikipedia_corpus.json")
    documents = flatten_corpus(corpus)
    print(f"   Loaded {len(corpus)} articles, {len(documents)} documents")

    # Use only first num_docs for extraction
    docs_to_process = documents[:num_docs]
    print(f"   Processing {len(docs_to_process)} documents")

    # Extract triples
    print("\n2. Extracting triples with LLM...")
    extractor = LLMExtractor()
    triples = extractor.extract_from_documents(docs_to_process)

    # Deduplicate
    triples = extractor.deduplicate_triples(triples)
    print(f"   Extracted {len(triples)} unique triples")

    # Save to cache
    print(f"\n3. Saving to cache: {TRIPLES_PATH}")
    stats = {
        "num_documents_processed": len(docs_to_process),
        "num_articles": len(corpus),
        "num_triples": len(triples)
    }
    cache_data = {
        "triples": triples,
        "stats": stats
    }
    os.makedirs(os.path.dirname(TRIPLES_PATH), exist_ok=True)
    with open(TRIPLES_PATH, "w") as f:
        json.dump(cache_data, f, indent=2)
    print(f"   Saved {len(triples)} triples to cache")

    return triples, stats


def load_cached_triples():
    """Load triples from cache if exists.

    Returns:
        Tuple of (triples, stats) or (None, None) if no cache
    """
    if os.path.exists(TRIPLES_PATH):
        with open(TRIPLES_PATH, "r") as f:
            data = json.load(f)
        return data["triples"], data.get("stats", {})
    return None, None


if __name__ == "__main__":
    force = "--force" in sys.argv
    triples, stats = extract_and_save_triples(num_docs=50, force_re_extract=force)

    if stats:
        print(f"\nSummary:")
        print(f"  Documents processed: {stats['num_documents_processed']}")
        print(f"  Triples extracted: {stats['num_triples']}")