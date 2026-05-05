"""Evaluation module comparing Flat RAG vs GraphRAG."""
import json
import os
import sys
from datetime import datetime

# Add src to path for direct imports when run as script
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.graph.knowledge_graph import KnowledgeGraph
from src.querying.processor import FlatRAG, QueryProcessor


class Evaluator:
    """Evaluate and compare Flat RAG vs GraphRAG performance."""

    def __init__(self, knowledge_graph: KnowledgeGraph, documents):
        """Initialize evaluator.

        Args:
            knowledge_graph: Built knowledge graph
            documents: Original documents for Flat RAG
        """
        self.kg = knowledge_graph
        self.documents = documents
        self.flatrag = FlatRAG(documents)

    def evaluate_question(self, question: str, max_hops: int = 2):
        """Evaluate a single question on both systems."""
        graphrag = QueryProcessor(self.kg)

        graph_result = graphrag.process_query(question, max_hops)
        flat_result = self.flatrag.query(question, top_k=3)

        return {
            "question": question,
            "graphrag_answer": graph_result["answer"],
            "flatrag_answer": flat_result["answer"],
            "graphrag_entity_found": graph_result["entity_found"],
            "flatrag_sources_count": len(flat_result.get("sources", [])),
            "graphrag_facts_count": len(graph_result.get("facts", []))
        }

    def evaluate_benchmark(self, questions, output_path="data/benchmark_results.json"):
        """Run benchmark evaluation."""
        print("=" * 60)
        print("RUNNING BENCHMARK EVALUATION")
        print("=" * 60)
        print(f"Questions: {len(questions)}")
        print(f"GraphRAG nodes: {self.kg.graph.number_of_nodes()}")
        print(f"Flat RAG documents: {len(self.documents)}")
        print("=" * 60)

        results = []
        hallucination_cases = []

        for i, question in enumerate(questions):
            print(f"\n[{i+1}/{len(questions)}] Q: {question}")

            result = self.evaluate_question(question)
            results.append(result)

            print(f"  GraphRAG: {result['graphrag_answer'][:80]}...")
            print(f"  FlatRAG: {result['flatrag_answer'][:80]}...")

            if self._is_hallucination(result):
                hallucination_cases.append(result)

        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_questions": len(questions),
            "graphrag_entities_found": sum(1 for r in results if r["graphrag_entity_found"]),
            "hallucination_cases": len(hallucination_cases),
            "results": results
        }

        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Total questions: {len(questions)}")
        print(f"GraphRAG entities found: {summary['graphrag_entities_found']}/{len(questions)}")
        print(f"Potential hallucinations in Flat RAG: {len(hallucination_cases)}")
        print(f"Results saved to: {output_path}")

        if hallucination_cases:
            print("\n--- HALLUCINATION CASES ---")
            for case in hallucination_cases:
                print(f"\nQ: {case['question']}")
                print(f"  FlatRAG: {case['flatrag_answer'][:100]}...")
                print(f"  GraphRAG: {case['graphrag_answer'][:100]}...")

        return summary

    def _is_hallucination(self, result):
        """Detect potential hallucination in Flat RAG vs GraphRAG."""
        if result["graphrag_entity_found"] and len(result["flatrag_answer"]) < 50:
            return True
        if result["graphrag_facts_count"] > 0 and "no relevant" in result["flatrag_answer"].lower():
            return True
        return False

    def cost_analysis(self, num_documents: int, num_triples: int, token_price_per_1k: float = 0.00015):
        """Estimate cost analysis."""
        extraction_tokens = num_documents * 500
        query_tokens = 200
        extraction_cost = (extraction_tokens / 1000) * token_price_per_1k
        query_cost = (query_tokens / 1000) * token_price_per_1k

        return {
            "documents_processed": num_documents,
            "triples_extracted": num_triples,
            "extraction_tokens": extraction_tokens,
            "estimated_extraction_cost": extraction_cost,
            "query_tokens_per_question": query_tokens,
            "estimated_query_cost": query_cost,
            "total_estimated_cost": extraction_cost + query_cost
        }