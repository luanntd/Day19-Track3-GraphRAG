"""LLM-based Entity and Relation Extraction."""
import os
import re
import json
from typing import List, Tuple, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

# Load .env file
load_dotenv()

Triple = Tuple[str, str, str]  # (subject, predicate, object)


class LLMExtractor:
    """Extract entities and relations using LLM (GPT-4o-mini via OpenAI API)."""

    def __init__(self, model: str = None, api_key: str = None):
        """Initialize LLM extractor.

        Args:
            model: Model name (default: from env or gpt-4o-mini)
            api_key: OpenAI API key (default: from env)
        """
        # Ensure .env is loaded
        load_dotenv()

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")

        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env")

        self.client = OpenAI(api_key=self.api_key)

    def extract_triples(self, text: str) -> List[Triple]:
        """Extract (subject, predicate, object) triples from text using LLM.

        Args:
            text: Input text to extract from

        Returns:
            List of (subject, predicate, object) triples
        """
        prompt = f"""You are a knowledge graph expert. Extract knowledge triples from the given text.

Extract only factual relationships about COMPANIES, PEOPLE, PRODUCTS, and TECHNOLOGIES.
For each triple, use: (subject, predicate, object)

Rules:
- Only extract facts explicitly stated in the text
- Use UPPERCASE for predicate names (e.g., FOUNDED_BY, ACQUIRED, IS_CEO_OF)
- Include year/date info in the object when present (e.g., "2015" or "$1 billion (2019)")
- Skip vague or generic statements
- Maximum 10 triples per text

Text: {text}

Return ONLY the triples, one per line, in this exact format:
(entity1, RELATION, entity2)"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise knowledge extraction system. Output only triples."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=500
            )

            result = response.choices[0].message.content.strip()
            triples = self._parse_triples(result)

            return triples

        except Exception as e:
            print(f"LLM extraction error: {e}")
            return []

    def _parse_triples(self, text: str) -> List[Triple]:
        """Parse triples from LLM output.

        Args:
            text: LLM response text

        Returns:
            List of (subject, predicate, object) triples
        """
        triples = []
        lines = text.split("\n")

        for line in lines:
            line = line.strip()
            # Match pattern: (entity, RELATION, entity)
            match = re.match(r'^\((.+?),\s*(.+?),\s*(.+?)\)$', line)
            if match:
                subject = match.group(1).strip()
                predicate = match.group(2).strip().upper()
                obj = match.group(3).strip()

                # Validate - skip if obviously bad
                if len(subject) > 2 and len(predicate) > 2 and len(obj) > 2:
                    triples.append((subject, predicate, obj))

        return triples

    def extract_from_documents(self, documents: List[Dict[str, Any]]) -> List[Triple]:
        """Extract triples from multiple documents.

        Args:
            documents: List of {"id": str, "title": str, "text": str}

        Returns:
            List of all extracted triples
        """
        all_triples = []

        print(f"Extracting triples from {len(documents)} documents using {self.model}...")

        for i, doc in enumerate(documents):
            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(documents)} documents...")

            triples = self.extract_triples(doc["text"])
            all_triples.extend(triples)

        print(f"  Total triples extracted: {len(all_triples)}")
        return all_triples

    def deduplicate_triples(self, triples: List[Triple]) -> List[Triple]:
        """Remove duplicate triples.

        Args:
            triples: List of (subject, predicate, object)

        Returns:
            Deduplicated list
        """
        unique = set()
        result = []

        for subj, pred, obj in triples:
            key = (subj.lower().strip(), pred.lower().strip(), obj.lower().strip())
            if key not in unique:
                unique.add(key)
                result.append((subj.strip(), pred.strip(), obj.strip()))

        return result