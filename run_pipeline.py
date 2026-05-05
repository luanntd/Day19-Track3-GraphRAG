"""Main GraphRAG Pipeline - Uses cached triples when available."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from src.crawl_wikipedia import load_corpus, flatten_corpus
from src.graph.knowledge_graph import KnowledgeGraph
from src.evaluation.evaluator import Evaluator


def main():
    print("=" * 60)
    print("GRAPHRAG PIPELINE")
    print("=" * 60)

    # Step 1: Load triples (from cache if available)
    print("\n1. Loading triples...")
    from src.extract_triples import load_cached_triples, extract_and_save_triples

    triples, stats = load_cached_triples()
    if triples is None:
        print("   No cache found, extracting...")
        triples, stats = extract_and_save_triples(num_docs=50)

    print(f"   Loaded {len(triples)} triples")
    print(f"   Stats: {stats}")

    # Step 2: Load documents for Flat RAG comparison
    print("\n2. Loading corpus for Flat RAG...")
    corpus = load_corpus("data/wikipedia_corpus.json")
    documents = flatten_corpus(corpus)
    print(f"   Loaded {len(corpus)} articles, {len(documents)} paragraphs")

    # Step 3: Build knowledge graph
    print("\n3. Building knowledge graph...")
    kg = KnowledgeGraph()
    kg.add_triples(triples)

    stats = kg.get_stats()
    print(f"   Nodes: {stats['num_nodes']}")
    print(f"   Edges: {stats['num_edges']}")
    print(f"   Relations: {len(stats['relations'])} types")

    # Step 4: Visualize
    print("\n4. Generating visualization...")
    kg.visualize("data/knowledge_graph.png")

    # Step 5: Run test queries
    print("\n5. Testing queries...")
    test_questions = [
        "Who founded OpenAI?",
        "When was Google founded?",
        "Who is the CEO of Microsoft?",
        "What companies does Alphabet own?",
        "What did Google acquire in 2006?",
        "Who developed ChatGPT?",
        "What is NVIDIA known for?",
        "When was Tesla founded?",
    ]

    query_processor = __import__('src.querying.processor', fromlist=['QueryProcessor']).QueryProcessor(kg)

    for q in test_questions:
        result = query_processor.process_query(q, max_hops=2)
        print(f"\nQ: {q}")
        print(f"A: {result['answer'][:200]}...")
        print("-" * 40)

    # Step 6: Run benchmark evaluation
    print("\n6. Running benchmark evaluation...")
    benchmark_questions = [
        "Who founded OpenAI?",
        "When was Google founded?",
        "Who is the CEO of Microsoft?",
        "What companies does Alphabet own?",
        "What did Google acquire in 2006?",
        "Who developed ChatGPT?",
        "What is NVIDIA known for?",
        "When was Tesla founded?",
        "Who founded NVIDIA?",
        "What year did Microsoft invest in OpenAI?",
        "Who is the founder of Tesla?",
        "What is the parent company of Google?",
        "What did Facebook acquire?",
        "Who founded Amazon?",
        "What products does Apple make?",
        "When was NVIDIA founded?",
        "What is ChatGPT?",
        "Who developed BERT?",
        "What companies are part of Meta?",
        "Where is OpenAI headquartered?",
    ]

    evaluator = Evaluator(kg, documents)
    summary = evaluator.evaluate_benchmark(benchmark_questions)

    # Step 7: Cost analysis
    print("\n7. Cost analysis...")
    costs = evaluator.cost_analysis(len(documents), len(triples))
    print(f"   Documents processed: {costs['documents_processed']}")
    print(f"   Triples extracted: {costs['triples_extracted']}")
    print(f"   Estimated extraction cost: ${costs['estimated_extraction_cost']:.4f}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    return kg, documents, summary


if __name__ == "__main__":
    kg, documents, summary = main()