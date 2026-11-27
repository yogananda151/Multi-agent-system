"""
graph_communities.py
Global Community Detection over the Chemistry Knowledge Graph (Microsoft GraphRAG, Edge et al. 2024).
Uses Leiden (if leidenalg/igraph available) or NetworkX Louvain modularity optimization
to group strongly coupled syllabus chapters and concepts into global communities
with synthesis summaries for cross-topic question generation.
"""

import os
import pickle
from typing import List, Dict, Any, Optional
import networkx as nx

from config import KG_PICKLE_PATH, CROSS_CHAPTER_PAIRS, DELETED_SYLLABUS_TOPICS
from rag.cross_chapter_pairer import CrossChapterPairer


class GraphCommunityDetector:
    """Detects global thematic concept communities across the Chemistry Knowledge Graph."""

    def __init__(self, kg_path: str = KG_PICKLE_PATH):
        self.kg_path = kg_path
        self.concept_graph = self._build_concept_graph()

    def _build_concept_graph(self) -> nx.Graph:
        """Builds an undirected weighted concept/chapter affinity graph from KG + CrossChapterPairer."""
        G = nx.Graph()

        # 1. Seed active syllabus chapters and cross-chapter couplings
        for pair in CROSS_CHAPTER_PAIRS:
            ch_a, ch_b = pair["chapter_A"], pair["chapter_B"]
            c_a, c_b = pair["concept_A"], pair["concept_B"]
            for ch in (ch_a, ch_b):
                if ch.lower() not in DELETED_SYLLABUS_TOPICS:
                    G.add_node(ch, kind="Chapter", chapter=ch)
            for c, ch in ((c_a, ch_a), (c_b, ch_b)):
                if ch.lower() not in DELETED_SYLLABUS_TOPICS:
                    G.add_node(c, kind="Concept", chapter=ch)
                    G.add_edge(ch, c, weight=2.0, relation="HAS_CONCEPT")
            if ch_a.lower() not in DELETED_SYLLABUS_TOPICS and ch_b.lower() not in DELETED_SYLLABUS_TOPICS:
                G.add_edge(
                    c_a, c_b, weight=3.0, relation="CROSS_COUPLED",
                    formula=pair["coupling_formula"], description=pair["description"]
                )
                G.add_edge(ch_a, ch_b, weight=2.5, relation="CHAPTER_COUPLED", formula=pair["coupling_formula"])

        # 2. Enrich with extended COUPLING_DB concepts
        for (c1, c2), info in CrossChapterPairer.COUPLING_DB.items():
            n1, n2 = c1.title(), c2.title()
            G.add_node(n1, kind="Concept")
            G.add_node(n2, kind="Concept")
            G.add_edge(n1, n2, weight=2.5, relation="CROSS_COUPLED", formula=info["formula"], description=info["description"])

        # 3. Incorporate Topic -> Subtopic links from persisted NetworkX KG if present
        if os.path.exists(self.kg_path):
            try:
                with open(self.kg_path, "rb") as f:
                    kg = pickle.load(f)
                for node, data in kg.nodes(data=True):
                    if data.get("type") == "Topic":
                        t_label = str(data.get("label", "")).strip()
                        if not t_label or t_label.lower() in DELETED_SYLLABUS_TOPICS:
                            continue
                        G.add_node(t_label, kind="Chapter", chapter=t_label)
                        for succ in kg.successors(node):
                            sdata = kg.nodes.get(succ, {})
                            if sdata.get("type") == "Subtopic":
                                s_label = str(sdata.get("label", "")).strip()
                                if s_label:
                                    G.add_node(s_label, kind="Concept", chapter=t_label)
                                    G.add_edge(t_label, s_label, weight=1.5, relation="HAS_SUBTOPIC")
            except Exception:
                pass

        return G

    def detect_communities(self, resolution: float = 1.1) -> List[Dict[str, Any]]:
        """Partitions the Chemistry concept graph into global communities via Leiden or Louvain."""
        if self.concept_graph.number_of_nodes() == 0:
            return []

        raw_comms: List[set] = []
        algorithm_used = "louvain"

        # Prefer Leiden if igraph + leidenalg are installed
        try:
            import igraph as ig
            import leidenalg
            nodes = list(self.concept_graph.nodes())
            node_idx = {n: i for i, n in enumerate(nodes)}
            ig_g = ig.Graph(n=len(nodes))
            edges = [(node_idx[u], node_idx[v]) for u, v in self.concept_graph.edges()]
            weights = [self.concept_graph[u][v].get("weight", 1.0) for u, v in self.concept_graph.edges()]
            ig_g.add_edges(edges)
            part = leidenalg.find_partition(
                ig_g,
                leidenalg.RBConfigurationVertexPartition,
                weights=weights if weights else None,
                resolution_parameter=resolution,
                seed=42,
            )
            raw_comms = [{nodes[i] for i in group} for group in part]
            algorithm_used = "leiden"
        except Exception:
            try:
                raw_comms = list(nx.algorithms.community.louvain_communities(
                    self.concept_graph, weight="weight", resolution=resolution, seed=42
                ))
                algorithm_used = "louvain"
            except Exception:
                raw_comms = list(nx.algorithms.community.greedy_modularity_communities(self.concept_graph))
                algorithm_used = "greedy_modularity"

        communities: List[Dict[str, Any]] = []
        for idx, member_set in enumerate(sorted(raw_comms, key=len, reverse=True), start=1):
            members = sorted(str(m) for m in member_set)
            chapters = sorted({
                str(self.concept_graph.nodes[m].get("chapter", m))
                for m in member_set
                if self.concept_graph.nodes[m].get("kind") == "Chapter" or "chapter" in self.concept_graph.nodes[m]
            })
            # Extract coupling formulas internal to this community
            formulas = []
            for u, v, edata in self.concept_graph.subgraph(member_set).edges(data=True):
                if edata.get("formula"):
                    formulas.append(edata["formula"])

            title_chapters = chapters[:3] if chapters else members[:3]
            title = " & ".join(title_chapters) + " Cluster"
            summary = (
                f"Global community linking {len(members)} chemistry entities across "
                f"{', '.join(chapters) if chapters else 'core concepts'}."
            )
            if formulas:
                summary += f" Key governing relations: {'; '.join(dict.fromkeys(formulas[:3]))}."

            communities.append({
                "community_id": f"COMM_{idx:02d}",
                "title": title,
                "algorithm": algorithm_used,
                "size": len(members),
                "chapters": chapters,
                "concepts": members[:12],
                "governing_formulas": list(dict.fromkeys(formulas)),
                "summary": summary,
            })

        return communities

    def query_communities(self, topic: str = "ALL", max_communities: int = 3) -> List[Dict[str, Any]]:
        """Returns global communities relevant to the requested topic, or largest cross-topic clusters."""
        communities = self.detect_communities()
        if not communities:
            return []
        t_norm = str(topic or "").strip().lower()
        if not t_norm or t_norm == "all":
            return communities[:max_communities]

        scored = []
        for comm in communities:
            blob = " ".join(comm.get("chapters", []) + comm.get("concepts", []) + [comm.get("title", "")]).lower()
            score = 2 if t_norm in blob else (1 if any(tok in blob for tok in t_norm.split() if len(tok) > 3) else 0)
            scored.append((score, comm.get("size", 0), comm))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:max_communities]]
