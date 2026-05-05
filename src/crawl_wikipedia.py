"""Crawl Wikipedia articles about AI companies to build a real corpus."""
import requests
import json
import time
import re
from typing import List, Dict, Any
from bs4 import BeautifulSoup

# List of AI company Wikipedia article titles
AI_COMPANY_PAGES = [
    "OpenAI",
    "Google",
    "Microsoft",
    "NVIDIA",
    "Tesla,_Inc.",
    "Meta_Platforms",
    "Amazon_(company)",
    "Apple_Inc.",
    "IBM",
    "DeepMind",
    "Anthropic",
    "Intel_Corporation",
    "Qualcomm",
    "Advanced_Micro_Devices",
    "Samsung_Electronics",
    "Tencent",
    "Baidu",
    "Alibaba_Group",
    "Salesforce",
    "Oracle_Corporation",
    "Adobe_Inc.",
    "Netflix",
    "Spotify",
    "Slack_Technologies",
    "Zoom_Video_Communications",
    "Uber",
    "Airbnb",
    "Stripe_(company)",
    "Square,_Inc.",
    "Shopify",
    "Twitter",
    "Snowflake_Inc.",
    "Databricks",
    "Palantir_Technologies",
    "C3.ai",
    "UiPath",
    "Automation_Anywhere",
    "Workfusion",
    "Blue Prism",
    "Cognitive_technology",
    "HPE",
    "Cisco_System",
    "SAP_SE",
    "ServiceNow",
    "Workday",
    "VMWare",
    "Citrix_Systems",
    "Symantec",
    "McAfee",
    "Palo_Alto_Networks",
    "Fortinet",
    "Check_Point_Software_Technologies",
    "CrowdStrike",
    "Okta",
    "Zendesk",
    "Atlassian",
    "Atlassian",
    "Slack_Technologies",
    "Discord_(software)",
    "Clubhouse_(software)",
    "Snap_Inc.",
    "Pinterest",
    "Reddit",
    "Wikipedia",
    "Wikimedia_Foundation",
    "Internet_Archive",
    "GitHub",
    "GitLab",
    "Bitbucket",
    "Stack_Overflow",
    "HackerRank",
    "LeetCode",
    "Kaggle",
    "DataRobot",
    "H2O.ai",
    "Dataiku",
    "Alteryx",
    "Trifacta",
    "Fivetran",
    "Airbyte",
    "dbt_Labs",
    "Matillion",
    "Informatica",
    "Talend",
    "MuleSoft",
    "Workato",
    "Zapier",
    "IFTTT",
    "AWS",
    "Google_Cloud",
    "Microsoft_Azure",
    "IBM_Cloud",
    "Oracle_Cloud",
    "Alibaba_Cloud",
    "Tencent_Cloud",
    "DigitalOcean",
    "Heroku",
    "Cloudflare",
    "Fastly",
    "Akamai_Technologies",
    "Cloudflare",
    "Datadog",
    "New_Relic",
    "AppDynamics",
    "Splunk",
    "Sumo_Logic",
    "Grafana_Labs",
    "Elastic_N.V.",
    "MongoDB",
    "Redis",
    "Neo4j",
    "CockroachDB",
    "Timescale",
    "PlanetScale",
    "SingleStore",
    "MemSQL",
]


def fetch_wikipedia_article(title: str) -> Dict[str, Any]:
    """Fetch a Wikipedia article and extract paragraphs.

    Args:
        title: Wikipedia article title

    Returns:
        Dictionary with article info
    """
    base_url = "https://en.wikipedia.org/wiki/"
    url = base_url + title

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GraphRAGResearch/1.0)"
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")

        # Get article title
        article_title = title.replace("_", " ")

        # Extract paragraphs from the main content
        paragraphs = []
        content_div = soup.find("div", {"id": "mw-content-text"})

        if content_div:
            for p in content_div.find_all("p"):
                text = p.get_text().strip()
                # Skip very short paragraphs and those with special characters
                if len(text) > 100 and not text.startswith("may refer to"):
                    # Remove citations like [1], [2], etc.
                    text = re.sub(r'\[.*?\]', '', text)
                    # Remove multiple spaces
                    text = re.sub(r'\s+', ' ', text)
                    paragraphs.append(text)

        return {
            "id": f"wiki_{title.lower().replace(' ', '_').replace(',', '')}",
            "title": article_title,
            "url": url,
            "paragraphs": paragraphs[:5]  # Keep top 5 paragraphs
        }

    except Exception as e:
        print(f"Error fetching {title}: {e}")
        return None


def crawl_wikipedia_corpus() -> List[Dict[str, Any]]:
    """Crawl Wikipedia articles for AI companies.

    Returns:
        List of article dictionaries
    """
    corpus = []
    seen_titles = set()

    print(f"Crawling {len(AI_COMPANY_PAGES)} Wikipedia articles...")

    for i, title in enumerate(AI_COMPANY_PAGES):
        if title in seen_titles:
            continue

        print(f"[{i+1}/{len(AI_COMPANY_PAGES)}] Fetching: {title}")
        article = fetch_wikipedia_article(title)

        if article and article["paragraphs"]:
            corpus.append(article)
            seen_titles.add(title)

        # Be respectful to Wikipedia
        time.sleep(0.5)

    return corpus


def save_corpus(corpus: List[Dict[str, Any]], filepath: str):
    """Save corpus to JSON file.

    Args:
        corpus: List of article dictionaries
        filepath: Path to save the JSON
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
    print(f"Corpus saved to {filepath} ({len(corpus)} articles)")


def load_corpus(filepath: str) -> List[Dict[str, Any]]:
    """Load corpus from JSON file.

    Args:
        filepath: Path to load the JSON

    Returns:
        List of article dictionaries
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_corpus(corpus: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Flatten corpus into list of text documents.

    Args:
        corpus: List of article dictionaries

    Returns:
        List of document dictionaries
    """
    documents = []

    for article in corpus:
        for i, para in enumerate(article["paragraphs"]):
            documents.append({
                "id": f"{article['id']}_p{i+1}",
                "title": article["title"],
                "url": article["url"],
                "text": para
            })

    return documents


if __name__ == "__main__":
    # Crawl Wikipedia
    corpus = crawl_wikipedia_corpus()

    # Save to JSON
    save_corpus(corpus, "data/wikipedia_corpus.json")

    # Flatten for processing
    documents = flatten_corpus(corpus)
    print(f"\nTotal documents (paragraphs): {len(documents)}")

    # Show sample
    if documents:
        print("\nSample document:")
        print(f"  ID: {documents[0]['id']}")
        print(f"  Title: {documents[0]['title']}")
        print(f"  Text: {documents[0]['text'][:200]}...")