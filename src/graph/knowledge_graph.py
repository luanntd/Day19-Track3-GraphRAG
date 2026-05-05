"""Build knowledge graph from triples using NetworkX."""
import json
import re
import networkx as nx
from typing import List, Dict, Any, Set, Tuple

Triple = Tuple[str, str, str]


class KnowledgeGraph:
    """Knowledge graph built from (subject, predicate, object) triples.

    Uses NetworkX as the underlying graph representation.
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity_data: Dict[str, Dict[str, Any]] = {}

    def add_triple(self, subject: str, predicate: str, obj: str):
        """Add a single triple to the graph.

        Args:
            subject: Source entity
            predicate: Relation type
            obj: Target entity/value
        """
        # Filter out non-entity "pronouns" like "The company"
        if subject.lower() in ["the company", "it", "he", "she", "they", "this", "that"]:
            return

        # Skip if subject or object is too short or looks like garbage
        if len(subject) < 2 or len(obj) < 2:
            return

        # Add nodes
        if subject not in self.graph:
            self.graph.add_node(subject)
            self.entity_data[subject] = {"type": "entity", "attributes": {}}

        if obj not in self.graph:
            self.entity_data[obj] = {"type": "entity", "attributes": {}}

        # Check if object looks like a value (year, amount) or entity
        if obj[0].isdigit() or obj.startswith("$") or obj.isdigit():
            # It's a value attribute, store as attribute
            if predicate not in self.entity_data[subject]["attributes"]:
                self.entity_data[subject]["attributes"][predicate] = []
            self.entity_data[subject]["attributes"][predicate].append(obj)
        else:
            # It's an entity relationship - add edge
            self.graph.add_edge(subject, obj, relation=predicate)

    def add_triples(self, triples: List[Triple]):
        """Add multiple triples to the graph.

        Args:
            triples: List of (subject, predicate, object) triples
        """
        for subj, pred, obj in triples:
            self.add_triple(subj, pred, obj)

    def get_neighbors(self, entity: str, max_hops: int = 1,
                      include_incoming: bool = True) -> Dict[str, List[str]]:
        """Get neighboring entities within N hops (correct BFS).

        Args:
            entity: Starting entity
            max_hops: Maximum number of hops to traverse
            include_incoming: Whether to include incoming edges

        Returns:
            Dictionary mapping relation type to list of neighbor entities
        """
        neighbors = {}

        if entity not in self.graph:
            return neighbors

        # BFS with proper level tracking
        visited: Set[str] = {entity}
        current_level: Set[str] = {entity}

        for hop in range(max_hops):
            next_level: Set[str] = set()

            for node in current_level:
                # Outgoing edges (node -> successor)
                for successor in self.graph.successors(node):
                    if successor not in visited:
                        next_level.add(successor)
                        edge_data = self.graph.get_edge_data(node, successor)
                        for _, attrs in edge_data.items():
                            rel = attrs.get("relation", "UNKNOWN")
                            if rel not in neighbors:
                                neighbors[rel] = []
                            if successor not in neighbors[rel]:
                                neighbors[rel].append(successor)

                # Incoming edges (predecessor -> node)
                if include_incoming:
                    for predecessor in self.graph.predecessors(node):
                        if predecessor not in visited:
                            next_level.add(predecessor)
                            edge_data = self.graph.get_edge_data(predecessor, node)
                            for _, attrs in edge_data.items():
                                rel = attrs.get("relation", "UNKNOWN")
                                # Use reverse relation for readability
                                if rel not in neighbors:
                                    neighbors[rel] = []
                                if predecessor not in neighbors[rel]:
                                    neighbors[rel].append(predecessor)

            visited.update(next_level)
            current_level = next_level

            # Early exit if no new nodes
            if not next_level:
                break

        return neighbors

    def find_entity(self, query: str) -> str:
        """Find entity in graph by name (case-insensitive partial match).

        Args:
            query: Search query

        Returns:
            Exact entity name if found, else None
        """
        query_lower = query.lower().strip()

        # Exact match
        if query in self.graph.nodes():
            return query

        # Case-insensitive match
        for node in self.graph.nodes():
            if node.lower() == query_lower:
                return node

        # Partial match
        for node in self.graph.nodes():
            if query_lower in node.lower() or node.lower() in query_lower:
                return node

        return None

    def textualize_path(self, entity: str, max_hops: int = 2) -> str:
        """Create a textual description of entity and its connections.

        Args:
            entity: The central entity
            max_hops: How many hops to include

        Returns:
            Natural language description of the entity and its connections
        """
        if entity not in self.graph:
            return f"{entity} not found in graph."

        lines = [f"{entity}:"]

        # Get attributes first
        if self.entity_data.get(entity, {}).get("attributes"):
            attrs = self.entity_data[entity]["attributes"]
            for pred, values in attrs.items():
                lines.append(f"  - {pred}: {', '.join(values)}")

        # Get relationships using corrected BFS
        neighbors = self.get_neighbors(entity, max_hops, include_incoming=True)
        for rel, neighbors_list in sorted(neighbors.items()):
            for neighbor in sorted(neighbors_list):
                lines.append(f"  - {rel}: {neighbor}")

        return "\n".join(lines)

    def query(self, question: str, max_hops: int = 2) -> str:
        """Answer a simple question about an entity.

        Args:
            question: Question text
            max_hops: Maximum hops for traversal

        Returns:
            Answer as text
        """
        # Extract entity from question
        entity = self._extract_entity_from_question(question)

        if not entity:
            return "Entity not found in knowledge graph."

        return self.textualize_path(entity, max_hops)

    def _extract_entity_from_question(self, question: str) -> str:
        """Extract entity name from question.

        Args:
            question: Question text

        Returns:
            Entity name or None
        """
        # Common question patterns
        q = question.lower()

        # Remove question words
        q = q.replace("who is ", "").replace("who was ", "")
        q = q.replace("what is ", "").replace("what was ", "")
        q = q.replace("when was ", "").replace("when did ", "")
        q = q.replace("where is ", "").replace("where was ", "")
        q = q.replace("how much ", "").replace("how many ", "")
        q = q.replace("which ", "")

        # Remove trailing prepostions and articles
        q = re.sub(r'\s+(is|was|were|are|does|did|does|of|the|a|an)\s*$', '', q)
        q = re.sub(r'^(who|what|when|where|how)\s+', '', q)
        q = q.strip('?., ')

        # Try to find in graph
        return self.find_entity(q)

    def get_all_facts_about(self, entity: str, max_hops: int = 2) -> List[Dict[str, str]]:
        """Get all facts about an entity as structured data.

        Args:
            entity: Entity to query
            max_hops: Maximum hops

        Returns:
            List of {"subject": ..., "predicate": ..., "object": ...}
        """
        facts = []

        if entity not in self.graph:
            return facts

        # Direct attributes
        if self.entity_data.get(entity, {}).get("attributes"):
            for pred, values in self.entity_data[entity]["attributes"].items():
                for val in values:
                    facts.append({
                        "subject": entity,
                        "predicate": pred,
                        "object": val
                    })

        # Relationships via BFS
        neighbors = self.get_neighbors(entity, max_hops, include_incoming=True)
        for rel, neighbors_list in neighbors.items():
            for neighbor in neighbors_list:
                # Determine direction
                if self.graph.has_edge(entity, neighbor):
                    facts.append({
                        "subject": entity,
                        "predicate": rel,
                        "object": neighbor
                    })
                elif self.graph.has_edge(neighbor, entity):
                    facts.append({
                        "subject": neighbor,
                        "predicate": rel,
                        "object": entity
                    })

        return facts

    def visualize(self, output_path: str = "data/knowledge_graph.png",
                  max_nodes: int = 100):
        """Generate visualization of the graph.

        Args:
            output_path: Path to save the PNG image
            max_nodes: Maximum nodes to display (for large graphs)
        """
        import matplotlib.pyplot as plt

        # Limit nodes for readability
        plot_graph = self.graph
        if self.graph.number_of_nodes() > max_nodes:
            # Get subgraph centered around most connected nodes
            degree_dict = dict(self.graph.degree())
            top_nodes = sorted(degree_dict.keys(), key=lambda x: degree_dict[x],
                              reverse=True)[:max_nodes]
            plot_graph = self.graph.subgraph(top_nodes)

        plt.figure(figsize=(20, 16))

        # Use spring layout with better spacing
        pos = nx.spring_layout(plot_graph, k=3, iterations=100, seed=42)

        # Draw nodes with size based on degree
        degrees = dict(plot_graph.degree())
        node_sizes = [300 + degrees[n] * 100 for n in plot_graph.nodes()]

        nx.draw_networkx_nodes(
            plot_graph, pos,
            node_color="lightblue",
            node_size=node_sizes,
            alpha=0.9
        )

        # Draw edges
        nx.draw_networkx_edges(
            plot_graph, pos,
            edge_color="gray",
            arrows=True,
            arrowsize=20,
            alpha=0.6,
            connectionstyle="arc3,rad=0.1"
        )

        # Draw labels
        nx.draw_networkx_labels(
            plot_graph, pos,
            font_size=7,
            font_weight="bold"
        )

        # Draw edge labels for smaller graphs
        if plot_graph.number_of_edges() < 50:
            edge_labels = nx.get_edge_attributes(plot_graph, "relation")
            nx.draw_networkx_edge_labels(
                plot_graph, pos,
                edge_labels=edge_labels,
                font_size=5
            )

        plt.title(f"Knowledge Graph ({plot_graph.number_of_nodes()} nodes, "
                 f"{plot_graph.number_of_edges()} edges)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor='white')
        plt.close()
        print(f"Graph visualization saved to {output_path}")

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the graph.

        Returns:
            Dictionary with graph statistics
        """
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "entities": sorted(list(self.graph.nodes())),
            "relations": sorted(list(set(
                self.graph[u][v][0].get("relation", "UNKNOWN")
                for u, v in self.graph.edges()
            ))),
            "avg_degree": sum(dict(self.graph.degree()).values()) / max(1, self.graph.number_of_nodes())
        }

    def save(self, filepath: str):
        """Save graph to file.

        Args:
            filepath: Path to save the graph
        """
        nx.write_gpickle(self.graph, filepath)
        # Also save entity data
        data = {"graph": filepath, "entity_data": self.entity_data}
        with open(filepath + ".meta.json", "w") as f:
            json.dump(data, f)
        print(f"Graph saved to {filepath}")

    def load(self, filepath: str):
        """Load graph from file.

        Args:
            filepath: Path to load the graph from
        """
        self.graph = nx.read_gpickle(filepath)
        # Load entity data
        meta_path = filepath + ".meta.json"
        try:
            with open(meta_path, "r") as f:
                data = json.load(f)
                self.entity_data = data.get("entity_data", {})
        except FileNotFoundError:
            self.entity_data = {}
        print(f"Graph loaded from {filepath}")