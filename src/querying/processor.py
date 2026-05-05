"""Query processing module for GraphRAG."""
import os
import re
from typing import List, Dict, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

from src.graph.knowledge_graph import KnowledgeGraph


class QueryProcessor:
    """Process queries using knowledge graph with LLM for final answer."""

    def __init__(self, knowledge_graph: KnowledgeGraph, model: str = None, api_key: str = None):
        """Initialize query processor.

        Args:
            knowledge_graph: The knowledge graph to query
            model: LLM model name
            api_key: OpenAI API key
        """
        self.kg = knowledge_graph
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")

        if self.api_key:
            self.llm = OpenAI(api_key=self.api_key)
        else:
            self.llm = None

    def process_query(self, question: str, max_hops: int = 2) -> Dict[str, Any]:
        """Process a query and return structured answer.

        Args:
            question: User question
            max_hops: Maximum graph traversal hops

        Returns:
            Dictionary with answer and supporting info
        """
        # Step 1: Extract main entity from question
        entity = self.kg.find_entity(question)

        if not entity:
            return {
                "question": question,
                "answer": "I couldn't find the entity you're asking about in the knowledge graph.",
                "entity_found": False,
                "facts": [],
                "sources": []
            }

        # Step 2: Get facts from graph
        facts = self.kg.get_all_facts_about(entity, max_hops)

        # Step 3: Build context from facts
        context = self._build_context(entity, facts)

        # Step 4: Generate answer using LLM if available
        if self.llm:
            answer = self._generate_answer(question, context, entity)
        else:
            answer = self._format_facts(facts)

        return {
            "question": question,
            "entity_found": True,
            "entity": entity,
            "answer": answer,
            "facts": facts,
            "context": context
        }

    def _build_context(self, entity: str, facts: List[Dict[str, str]]) -> str:
        """Build context string from facts.

        Args:
            entity: Main entity
            facts: List of facts

        Returns:
            Context string for LLM
        """
        if not facts:
            return f"No information found about {entity}."

        lines = [f"Information about {entity}:"]

        # Group facts by predicate
        by_predicate = {}
        for fact in facts:
            pred = fact["predicate"]
            if pred not in by_predicate:
                by_predicate[pred] = []
            by_predicate[pred].append(fact["object"])

        for pred, objects in sorted(by_predicate.items()):
            if pred.isupper():  # Relation
                for obj in objects:
                    lines.append(f"  - {pred}: {obj}")
            else:  # Attribute
                lines.append(f"  - {pred}: {', '.join(objects)}")

        return "\n".join(lines)

    def _generate_answer(self, question: str, context: str, entity: str) -> str:
        """Generate natural language answer using LLM.

        Args:
            question: Original question
            context: Retrieved context
            entity: Identified entity

        Returns:
            Natural language answer
        """
        prompt = f"""Based on the following information from a knowledge graph, answer the question.

Question: {question}

Knowledge Graph Information:
{context}

Instructions:
- Answer the question directly based on the provided information
- If the information is insufficient, say so
- Be concise and factual
- Do not make up information"""

        try:
            response = self.llm.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant answering questions based on knowledge graphs."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=300
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            return f"Error generating answer: {e}"

    def _format_facts(self, facts: List[Dict[str, str]]) -> str:
        """Format facts as text (fallback when no LLM).

        Args:
            facts: List of facts

        Returns:
            Formatted string
        """
        if not facts:
            return "No facts found."

        lines = []
        for fact in facts:
            lines.append(f"- {fact['subject']} {fact['predicate']} {fact['object']}")

        return "\n".join(lines)

    def batch_query(self, questions: List[str], max_hops: int = 2) -> List[Dict[str, Any]]:
        """Process multiple queries.

        Args:
            questions: List of questions
            max_hops: Maximum hops

        Returns:
            List of results
        """
        results = []
        for q in questions:
            result = self.process_query(q, max_hops)
            results.append(result)
        return results


class FlatRAG:
    """Simple Flat RAG implementation using ChromaDB for comparison."""

    def __init__(self, documents: List[Dict[str, Any]] = None):
        """Initialize Flat RAG.

        Args:
            documents: List of {"id": str, "title": str, "text": str}
        """
        self.documents = documents or []
        self.embeddings = None
        self._build_index()

    def _build_index(self):
        """Build ChromaDB index."""
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            self.client = chromadb.Client()
            self.collection = self.client.create_collection("documents")

            # Simple embedding using OpenAI
            if self.documents:
                texts = [d["text"] for d in self.documents]
                ids = [d["id"] for d in self.documents]

                # Store originals for retrieval
                self.texts_by_id = {d["id"]: d for d in self.documents}

                # Add to collection
                self.collection.add(
                    documents=texts,
                    ids=ids
                )

        except Exception as e:
            print(f"ChromaDB initialization error: {e}")
            self.collection = None

    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Query Flat RAG.

        Args:
            question: Query text
            top_k: Number of results

        Returns:
            Results dictionary
        """
        if not self.collection:
            return {
                "question": question,
                "answer": "Flat RAG not initialized properly.",
                "sources": []
            }

        try:
            results = self.collection.query(
                query_texts=[question],
                n_results=top_k
            )

            docs = results.get("documents", [[]])[0]
            ids = results.get("ids", [[]])[0]

            # Build answer
            if docs:
                context = "\n\n".join(docs)
                answer = f"Based on {len(docs)} relevant documents:\n\n" + context[:500]
                if len(context) > 500:
                    answer += "..."

                return {
                    "question": question,
                    "answer": answer,
                    "sources": [self.texts_by_id.get(id_, {"id": id_}) for id_ in ids]
                }
            else:
                return {
                    "question": question,
                    "answer": "No relevant documents found.",
                    "sources": []
                }

        except Exception as e:
            return {
                "question": question,
                "answer": f"Error: {e}",
                "sources": []
            }

    def batch_query(self, questions: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """Query multiple questions.

        Args:
            questions: List of questions
            top_k: Results per question

        Returns:
            List of results
        """
        return [self.query(q, top_k) for q in questions]