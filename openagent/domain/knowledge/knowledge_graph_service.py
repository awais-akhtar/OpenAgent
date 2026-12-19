"""G25: Neo4j-style knowledge graph building and reasoning."""

from __future__ import annotations

import logging
import json
from collections import Counter
from typing import Any
from uuid import uuid4

from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.limits import (
    KNOWLEDGE_GRAPH_MAX_EDGES_PER_PROJECT,
    KNOWLEDGE_GRAPH_MAX_NODES_PER_PROJECT,
)

logger = logging.getLogger(__name__)


class Node:
    """Knowledge graph node."""

    def __init__(self, node_id: str, label: str, properties: dict[str, Any]):
        self.id = node_id
        self.label = label
        self.properties = properties

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "properties": self.properties}


class Edge:
    """Knowledge graph edge/relationship."""

    def __init__(
        self,
        edge_id: str,
        source: str,
        target: str,
        rel_type: str,
        properties: dict[str, Any],
    ):
        self.id = edge_id
        self.source = source
        self.target = target
        self.type = rel_type
        self.properties = properties

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "type": self.type,
            "properties": self.properties,
        }


class KnowledgeGraphService:
    """Neo4j-style knowledge graph for reasoning and semantic understanding."""

    def __init__(
        self,
        store: OpenAgentStore | None = None,
        *,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ):
        self.store = store
        self.max_nodes = max_nodes or KNOWLEDGE_GRAPH_MAX_NODES_PER_PROJECT
        self.max_edges = max_edges or KNOWLEDGE_GRAPH_MAX_EDGES_PER_PROJECT
        self._counts: Counter[tuple[str, str]] = Counter()
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self.indexes = {}
        self.node_metadata: dict[str, dict[str, Any]] = {}
        self.edge_metadata: dict[str, dict[str, Any]] = {}
        if store is not None:
            with store.session() as connection:
                # The rowid order preserves the original insertion age used by
                # the bounded in-memory eviction policy after a restart.
                stored_nodes = connection.execute(
                    "SELECT * FROM g25_graph_nodes ORDER BY rowid"
                ).fetchall()
                stored_edges = connection.execute(
                    "SELECT * FROM g25_graph_edges ORDER BY rowid"
                ).fetchall()
            for row in stored_nodes:
                self.nodes[row["id"]] = Node(
                    row["id"], row["label"], json.loads(row["properties_json"])
                )
                self.node_metadata[row["id"]] = {
                    "project": row["project"],
                    "owner": row["owner"],
                }
                self._counts["node", row["project"]] += 1
            for row in stored_edges:
                self.edges[row["id"]] = Edge(
                    row["id"],
                    row["source"],
                    row["target"],
                    row["type"],
                    json.loads(row["properties_json"]),
                )
                self.edge_metadata[row["id"]] = {
                    "project": row["project"],
                    "owner": row["owner"],
                }
                self._counts["edge", row["project"]] += 1
            # Rows above the cap stay in the database; only the working graph is bounded.
            for project in {project for _, project in self._counts}:
                self._evict_oldest(project)

    def _evict_oldest(self, project: str) -> None:
        """Drop the oldest nodes, then edges, of one project while it is above its cap.

        An evicted node takes its edges with it, so no edge points at a missing node.
        """
        while self._counts["node", project] > self.max_nodes:
            victim = next(
                i for i in self.nodes if self.node_metadata[i]["project"] == project
            )
            for edge_id in [
                i for i, e in self.edges.items() if victim in (e.source, e.target)
            ]:
                self._drop("edge", edge_id)
            self._drop("node", victim)
        while self._counts["edge", project] > self.max_edges:
            self._drop(
                "edge",
                next(
                    i for i in self.edges if self.edge_metadata[i]["project"] == project
                ),
            )

    def _drop(self, kind: str, item_id: str) -> None:
        items, meta = (
            (self.nodes, self.node_metadata)
            if kind == "node"
            else (self.edges, self.edge_metadata)
        )
        del items[item_id]
        self._counts[kind, meta.pop(item_id)["project"]] -= 1

    def create_node(
        self,
        label: str,
        properties: dict[str, Any],
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Create knowledge graph node."""
        node_id = str(uuid4())
        node = Node(node_id, label, properties)
        if self.store is not None:
            with self.store.session() as connection:
                connection.execute(
                    "INSERT INTO g25_graph_nodes (id, project, owner, label, properties_json) VALUES (?, ?, ?, ?, ?)",
                    (node_id, project, owner, label, json.dumps(properties)),
                )
        self.nodes[node_id] = node
        self.node_metadata[node_id] = {"project": project, "owner": owner}
        self._counts["node", project] += 1
        self._evict_oldest(project)
        logger.info(
            f"Created node: {label} ({node_id}) (project={project}, owner={owner})"
        )
        result = node.to_dict()
        result["project"] = project
        result["owner"] = owner
        return result

    def create_edge(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        properties: dict[str, Any] | None = None,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Create relationship between nodes."""
        if source_id not in self.nodes or target_id not in self.nodes:
            return {"error": "Source or target node not found"}

        # Verify source and target belong to same project/owner
        source_meta = self.node_metadata.get(source_id, {})
        target_meta = self.node_metadata.get(target_id, {})
        if (
            source_meta.get("project") != project
            or target_meta.get("project") != project
            or source_meta.get("owner") != owner
            or target_meta.get("owner") != owner
        ):
            return {
                "error": "Source and target nodes must belong to this project and owner"
            }

        edge_id = str(uuid4())
        edge = Edge(edge_id, source_id, target_id, rel_type, properties or {})
        if self.store is not None:
            with self.store.session() as connection:
                connection.execute(
                    """INSERT INTO g25_graph_edges
                       (id, project, owner, source, target, type, properties_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        edge_id,
                        project,
                        owner,
                        source_id,
                        target_id,
                        rel_type,
                        json.dumps(properties or {}),
                    ),
                )
        self.edges[edge_id] = edge
        self.edge_metadata[edge_id] = {"project": project, "owner": owner}
        self._counts["edge", project] += 1
        self._evict_oldest(project)
        logger.info(
            f"Created edge: {rel_type} ({source_id} -> {target_id}) (project={project}, owner={owner})"
        )
        result = edge.to_dict()
        result["project"] = project
        result["owner"] = owner
        return result

    def _in_scope(
        self, kind: str, item_id: str, project: str | None, owner: str | None
    ) -> bool:
        """True when no scope is requested, or the node/edge belongs to project and owner."""
        if project is None and owner is None:
            return True
        meta = (self.node_metadata if kind == "node" else self.edge_metadata).get(
            item_id, {}
        )
        return (project is None or meta.get("project") == project) and (
            owner is None or meta.get("owner") == owner
        )

    def find_node(
        self,
        label: str | None = None,
        *,
        project: str | None = None,
        owner: str | None = None,
        **properties,
    ) -> list[Node]:
        """Find nodes by label and properties, optionally scoped to project/owner."""
        results = []
        for node_id, node in self.nodes.items():
            if not self._in_scope("node", node_id, project, owner):
                continue
            if label and node.label != label:
                continue
            if all(node.properties.get(k) == v for k, v in properties.items()):
                results.append(node)
        return results

    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 3,
        project: str | None = None,
        owner: str | None = None,
    ) -> list[list[str]]:
        """Find paths between nodes (BFS).

        When project and owner are given the walk only crosses edges belonging
        to them, so a path cannot be assembled out of another owner's edges.
        """
        from collections import deque

        def allowed(edge_id: str) -> bool:
            return self._in_scope("edge", edge_id, project, owner)

        if (
            source_id not in self.nodes
            or target_id not in self.nodes
            or not self._in_scope("node", source_id, project, owner)
            or not self._in_scope("node", target_id, project, owner)
        ):
            return []

        if source_id == target_id:
            # A trivial path is only valid for a node the caller may see.
            if (project is not None or owner is not None) and not self._in_scope(
                "node", source_id, project, owner
            ):
                return []
            return [[source_id]] if source_id in self.nodes else []

        # One pass over the edges; each node then reads only its own, in insertion order.
        targets: dict[str, list[str]] = {}
        for edge_id, edge in self.edges.items():
            if (
                allowed(edge_id)
                and edge.source in self.nodes
                and edge.target in self.nodes
                and self._in_scope("node", edge.source, project, owner)
                and self._in_scope("node", edge.target, project, owner)
            ):
                targets.setdefault(edge.source, []).append(edge.target)

        visited = set()
        queue = deque([(source_id, [source_id])])
        paths = []

        while queue and len(paths) < 5:
            current, path = queue.popleft()

            if current == target_id:
                paths.append(path)
                continue

            if len(path) >= max_depth or current in visited:
                continue

            visited.add(current)

            for next_node in targets.get(current, ()):
                if next_node not in visited:
                    queue.append((next_node, path + [next_node]))

        return paths

    def find_paths(
        self,
        start_label: str,
        end_label: str,
        project: str = "default",
        owner: str = "default",
    ) -> list[list[dict[str, Any]]]:
        """Alias: Find paths between node labels (for route compatibility)."""

        def mine(node) -> bool:
            meta = self.node_metadata.get(node.id, {})
            return meta.get("project") == project and meta.get("owner") == owner

        start_nodes = [
            n for n in self.nodes.values() if n.label == start_label and mine(n)
        ]
        end_nodes = [n for n in self.nodes.values() if n.label == end_label and mine(n)]

        all_paths = []
        for start in start_nodes:
            for end in end_nodes:
                paths = self.find_path(start.id, end.id, project=project, owner=owner)
                for path in paths:
                    all_paths.append(
                        [self.nodes[nid].to_dict() for nid in path if nid in self.nodes]
                    )
        return all_paths

    def get_node_context(
        self,
        node_id: str,
        depth: int = 2,
        project: str | None = None,
        owner: str | None = None,
    ) -> dict[str, Any]:
        """Get node and its relationships, optionally scoped to project/owner."""
        if node_id not in self.nodes or not self._in_scope(
            "node", node_id, project, owner
        ):
            return {"error": "Node not found"}

        node = self.nodes[node_id]
        connected_edges = []

        for edge_id, edge in self.edges.items():
            if not self._in_scope("edge", edge_id, project, owner):
                continue
            if edge.source == node_id or edge.target == node_id:
                connected_edges.append(edge.to_dict())

        return {
            "node": node.to_dict(),
            "connected_edges": connected_edges,
            "connection_count": len(connected_edges),
        }

    def query_graph(
        self, query: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Execute a simple graph query (Neo4j-like Cypher subset)."""
        # Simple pattern: find nodes matching keywords
        keywords = query.lower().split()
        matching_nodes = []

        for node_id, node in self.nodes.items():
            node_meta = self.node_metadata.get(node_id, {})
            if node_meta.get("project") != project or node_meta.get("owner") != owner:
                continue
            if any(kw in node.label.lower() for kw in keywords):
                result = node.to_dict()
                result["project"] = project
                result["owner"] = owner
                matching_nodes.append(result)

        return {
            "query": query,
            "results": matching_nodes,
            "result_count": len(matching_nodes),
        }

    def get_graph_stats(
        self, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any]:
        """Get graph statistics, optionally scoped to project/owner."""
        nodes = [
            n
            for nid, n in self.nodes.items()
            if self._in_scope("node", nid, project, owner)
        ]
        edges = [
            e
            for eid, e in self.edges.items()
            if self._in_scope("edge", eid, project, owner)
        ]
        return {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "node_labels": list(set(n.label for n in nodes)),
            "relationship_types": list(set(e.type for e in edges)),
        }

    def export_graph(
        self, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any]:
        """Export the graph, optionally scoped to project/owner."""
        return {
            "nodes": [
                n.to_dict()
                for nid, n in self.nodes.items()
                if self._in_scope("node", nid, project, owner)
            ],
            "edges": [
                e.to_dict()
                for eid, e in self.edges.items()
                if self._in_scope("edge", eid, project, owner)
            ],
            "stats": self.get_graph_stats(project=project, owner=owner),
        }
