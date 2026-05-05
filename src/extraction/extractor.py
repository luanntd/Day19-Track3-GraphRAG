"""Entity and Relation Extraction from text using LLM."""
import re
from typing import List, Tuple

Triple = Tuple[str, str, str]  # (subject, predicate, object)


class EntityExtractor:
    """Extract entities and relations from text using LLM.

    This implementation uses pattern matching as a fallback when LLM is not available.
    The extract_triples_llm() method provides the LLM-based approach.
    """

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def extract_triples(self, text: str) -> List[Triple]:
        """Extract (subject, predicate, object) triples from text.

        Args:
            text: Input text to extract from

        Returns:
            List of (subject, predicate, object) triples
        """
        if self.llm_client:
            return self.extract_triples_llm(text)
        return self.extract_triples_pattern(text)

    def extract_triples_pattern(self, text: str) -> List[Triple]:
        """Extract triples using pattern matching (fallback)."""
        triples = []

        # Split sentences intelligently - don't split on periods that are part of numbers or abbreviations
        # First protect numbers like $1.65 by temporarily replacing
        protected_text = re.sub(r'(\$[\d,]+)\.(\d+)', r'\1DOT\2', text)
        # Also protect common abbreviations
        protected_text = re.sub(r'\bDr\.', 'DrDOT', protected_text)
        protected_text = re.sub(r'\bMr\.', 'MrDOT', protected_text)
        protected_text = re.sub(r'\bMrs\.', 'MrsDOT', protected_text)
        protected_text = re.sub(r'\bMs\.', 'MsDOT', protected_text)
        protected_text = re.sub(r'\bInc\.', 'IncDOT', protected_text)
        protected_text = re.sub(r'\bCorp\.', 'CorpDOT', protected_text)

        sentences = protected_text.replace("!", ".").replace("?", ".").split(".")
        # Restore protected periods
        sentences = [s.replace("DOT", ".") for s in sentences]

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 5:
                continue

            # Skip sentences starting with pronouns or lowercase
            first_word = sentence.split()[0] if sentence.split() else ""
            if first_word.lower() in ["it", "he", "she", "they", "this", "that"]:
                continue

            # Pattern: X was founded by Y and Z ... in N
            match = re.match(
                r"(.+?) was founded by (.+?) in (\d{4})\.?$",
                sentence
            )
            if match:
                entity, founders_str, year = match.groups()
                entity = entity.strip()
                # Split founders by " and " and ","
                founders_str = founders_str.replace(", and ", " and ")
                founders = [f.strip() for f in re.split(r",\s*|\s+and\s+", founders_str) if f.strip()]
                for founder in founders:
                    triples.append((entity, "FOUNDED_BY", founder))
                triples.append((entity, "FOUNDED_IN", year))
                continue

            # Pattern: X was founded in N
            match = re.match(
                r"(.+?) was founded in (\d{4})\.?$",
                sentence
            )
            if match:
                entity, year = match.groups()
                triples.append((entity.strip(), "FOUNDED_IN", year.strip()))
                continue

            # Pattern: X invested $Y in Z in N
            match = re.match(
                r"(.+?) invested (\$[\d,]+(?:\s*billion|\s*million)?) in (.+?) in (\d{4})",
                sentence
            )
            if match:
                investor, amount, company, year = match.groups()
                triples.append((investor.strip(), "INVESTED_IN", company.strip()))
                triples.append((company.strip(), "RECEIVED_INVESTMENT", f"{amount} ({year})"))
                continue

            # Pattern: X is the CEO of Y
            match = re.match(
                r"(.+?) is the CEO of (.+?)\.?$",
                sentence
            )
            if match:
                person, company = match.groups()
                triples.append((person.strip(), "IS_CEO_OF", company.strip()))
                continue

            # Pattern: X became CEO in Y
            match = re.match(
                r"(.+?) became CEO in (\d{4})",
                sentence
            )
            if match:
                person, year = match.groups()
                triples.append((person.strip(), "BECAME_CEO_IN", year.strip()))
                continue

            # Pattern: X is the parent company of Y
            match = re.match(
                r"(.+?) is the parent company of (.+?)\.?$",
                sentence
            )
            if match:
                parent, child = match.groups()
                triples.append((parent.strip(), "IS_PARENT_OF", child.strip()))
                continue

            # Pattern: X acquired Y in N for $Z
            match = re.match(
                r"(.+?) acquired (.+?) in (\d{4}) for (\$[\d,.]+\s*(?:billion|million)?)",
                sentence
            )
            if match:
                acquirer, acquired, year, amount = match.groups()
                triples.append((acquirer.strip(), "ACQUIRED", acquired.strip()))
                triples.append((acquired.strip(), "ACQUIRED_BY_IN", f"{amount} ({year})"))
                continue

            # Pattern: X owns Y, Z, and W
            match = re.match(
                r"(.+?) owns (.+?)\.?$",
                sentence
            )
            if match:
                owner, owned = match.groups()
                # Split by ", " and ", and "
                owned = owned.replace(", and ", ", ")
                for item in owned.split(", "):
                    item = item.strip().rstrip(".")
                    if item:
                        triples.append((owner.strip(), "OWNS", item))
                continue

            # Pattern: X is a Y developed by Z
            match = re.match(
                r"(.+?) is .+? developed by (.+?)\.?$",
                sentence
            )
            if match:
                product, developer = match.groups()
                triples.append((developer.strip(), "DEVELOPED", product.strip()))
                continue

            # Pattern: X was launched in Y
            match = re.match(
                r"(.+?) was launched in (\d{4})",
                sentence
            )
            if match:
                product, year = match.groups()
                triples.append((product.strip(), "LAUNCHED_IN", year.strip()))
                continue

            # Pattern: X is known for Y
            match = re.match(
                r"(.+?) is known for (.+?)\.?$",
                sentence
            )
            if match:
                entity, known_for = match.groups()
                triples.append((entity.strip(), "KNOWN_FOR", known_for.strip()))
                continue

            # Pattern: X is headquartered in Y
            match = re.match(
                r"(.+?) is headquartered in (.+?)\.?$",
                sentence
            )
            if match:
                entity, location = match.groups()
                triples.append((entity.strip(), "HEADQUARTERED_IN", location.strip()))
                continue

            # Pattern: X produces Y
            match = re.match(
                r"(.+?) produces (.+?)\.?$",
                sentence
            )
            if match:
                entity, products = match.groups()
                triples.append((entity.strip(), "PRODUCES", products.strip()))
                continue

            # Pattern: X became popular in Y
            match = re.match(
                r"(.+?) became popular in (\d{4})",
                sentence
            )
            if match:
                entity, year = match.groups()
                triples.append((entity.strip(), "BECAME_POPULAR_IN", year.strip()))
                continue

        return triples

    def extract_triples_llm(self, text: str) -> List[Triple]:
        """Extract triples using LLM (requires OpenAI API key).

        This is the preferred method when API key is available.
        """
        if not self.llm_client:
            raise ValueError("LLM client not configured")

        prompt = f"""Extract knowledge triples from the following text.
Return each triple as: (subject, predicate, object)

Text: {text}

Triples:"""

        response = self.llm_client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        result = response.choices[0].message.content
        triples = []

        for line in result.strip().split("\n"):
            line = line.strip()
            if line.startswith("(") and line.endswith(")"):
                # Parse the triple
                inner = line[1:-1]
                parts = inner.split(",")
                if len(parts) == 3:
                    subject = parts[0].strip().strip('"')
                    predicate = parts[1].strip().strip('"')
                    obj = parts[2].strip().strip('"')
                    triples.append((subject, predicate, obj))

        return triples

    def deduplicate_triples(self, triples: List[Triple]) -> List[Triple]:
        """Remove duplicate triples and merge similar ones.

        Args:
            triples: List of (subject, predicate, object)

        Returns:
            Deduplicated list of triples
        """
        unique = set()
        result = []

        for subj, pred, obj in triples:
            # Normalize for comparison
            key = (subj.lower(), pred.lower(), obj.lower())
            if key not in unique:
                unique.add(key)
                result.append((subj, pred, obj))

        return result