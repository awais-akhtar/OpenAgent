"""G25: Advanced reasoning - multi-turn chains, complex analysis, semantic understanding."""

from __future__ import annotations

import logging
import json
import threading
from typing import Any
from uuid import uuid4

from ...infrastructure.persistence.storage import OpenAgentStore

logger = logging.getLogger(__name__)


class ReasoningChain:
    """Multi-step reasoning chain."""

    def __init__(self, chain_id: str, topic: str):
        self.id = chain_id
        self.topic = topic
        self.steps = []
        self.conclusions = []

    def add_step(self, step_type: str, input_data: str, output_data: str) -> None:
        """Add reasoning step."""
        self.steps.append(
            {
                "type": step_type,
                "input": input_data,
                "output": output_data,
                "step_num": len(self.steps) + 1,
            }
        )

    def add_conclusion(self, conclusion: str) -> None:
        """Add conclusion."""
        self.conclusions.append(conclusion)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "topic": self.topic,
            "steps": [dict(step) for step in self.steps],
            "conclusions": list(self.conclusions),
            "depth": len(self.steps),
        }


class AdvancedReasoningService:
    """Multi-turn reasoning and semantic understanding."""

    def __init__(self, store: OpenAgentStore | None = None):
        self.store = store
        # Guards chains, chain_metadata and memory_store (threaded server).
        self._lock = threading.RLock()
        self.chains: dict[str, ReasoningChain] = {}
        self.memory_store = {}
        self.chain_metadata: dict[str, dict[str, Any]] = {}

    def create_reasoning_chain(
        self, topic: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Create new reasoning chain."""
        chain_id = str(uuid4())
        chain = ReasoningChain(chain_id, topic)
        with self._lock:
            if self.store is not None:
                with self.store.session() as connection:
                    connection.execute(
                        """INSERT INTO g25_reasoning_chains
                           (id, project, owner, topic, steps_json, conclusions_json)
                           VALUES (?, ?, ?, ?, '[]', '[]')""",
                        (chain_id, project, owner, topic),
                    )
            if self.store is None:
                self.chains[chain_id] = chain
                self.chain_metadata[chain_id] = {"project": project, "owner": owner}
        logger.info("Created reasoning chain %s", chain_id)
        return {
            "chain_id": chain_id,
            "topic": topic,
            "project": project,
            "owner": owner,
        }

    @staticmethod
    def _chain_from_row(row: Any) -> ReasoningChain:
        steps = json.loads(row["steps_json"])
        conclusions = json.loads(row["conclusions_json"])
        if (
            not isinstance(steps, list)
            or any(not isinstance(step, dict) for step in steps)
            or not isinstance(conclusions, list)
            or any(not isinstance(item, str) for item in conclusions)
        ):
            raise ValueError("Reasoning chain state has an invalid shape.")
        chain = ReasoningChain(row["id"], row["topic"])
        chain.steps = steps
        chain.conclusions = conclusions
        return chain

    def add_reasoning_step(
        self,
        chain_id: str,
        step_type: str,
        input_data: str,
        output_data: str,
        *,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Append a scoped step under the database write lock when persistence is enabled."""
        if self.store is not None:
            with self.store.session() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM g25_reasoning_chains WHERE id=? AND project=? AND owner=?",
                    (chain_id, project, owner),
                ).fetchone()
                if row is None:
                    return {"error": "Chain not found"}
                chain = self._chain_from_row(row)
                chain.add_step(step_type, input_data, output_data)
                connection.execute(
                    "UPDATE g25_reasoning_chains SET steps_json=? WHERE id=? AND project=? AND owner=?",
                    (json.dumps(chain.steps), chain_id, project, owner),
                )
                step_num = len(chain.steps)
        else:
            with self._lock:
                chain = self.chains.get(chain_id)
                if chain is None or self.chain_metadata.get(chain_id) != {
                    "project": project,
                    "owner": owner,
                }:
                    return {"error": "Chain not found"}
                chain.add_step(step_type, input_data, output_data)
                step_num = len(chain.steps)
        return {"chain_id": chain_id, "step_num": step_num, "step_type": step_type}

    def analyze_semantically(self, text: str) -> dict[str, Any]:
        """Semantic analysis of text."""
        words = text.split()
        sentences = text.split(".")
        concepts = self._extract_concepts(text)

        return {
            "word_count": len(words),
            "sentence_count": len([s for s in sentences if s.strip()]),
            "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
            "entities": self._extract_entities(text),
            "concepts": concepts,
            "concept_count": len(concepts),
            "sentiment": self._analyze_sentiment(text),
        }

    def _extract_entities(self, text: str) -> list[str]:
        """Extract named entities."""
        import re

        # Simple: find capitalized words
        entities = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", text)
        return list(dict.fromkeys(entities))[:5]

    def _extract_concepts(self, text: str) -> list[str]:
        """Extract key concepts."""
        words = text.lower().split()
        stop_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "in",
            "is",
            "to",
            "of",
            "for",
            "with",
        }
        concepts = [w for w in words if w not in stop_words and len(w) > 4]

        from collections import Counter

        counts = Counter(concepts)
        return [c for c, _ in counts.most_common(5)]

    def _analyze_sentiment(self, text: str) -> str:
        """Simple sentiment analysis."""
        positive_words = {"good", "great", "excellent", "amazing", "wonderful"}
        negative_words = {"bad", "terrible", "awful", "horrible", "poor"}

        import re

        words = re.findall(r"[a-z]+", text.lower())
        pos_count = sum(word in positive_words for word in words)
        neg_count = sum(word in negative_words for word in words)

        if pos_count > neg_count:
            return "positive"
        elif neg_count > pos_count:
            return "negative"
        else:
            return "neutral"

    def complex_reasoning(self, query: str, context: str) -> dict[str, Any]:
        """Complex multi-step reasoning."""
        chain = ReasoningChain(str(uuid4()), query)

        # Step 1: Analyze question
        chain.add_step("question_analysis", query, f"Analyzing: {query}")

        # Step 2: Extract context
        chain.add_step("context_extraction", context, f"Context length: {len(context)}")

        # Step 3: Semantic analysis
        analysis = self.analyze_semantically(context)
        chain.add_step("semantic_analysis", context, json.dumps(analysis, default=str))

        # Step 4: Reasoning
        reasoning = f"Based on {analysis['concept_count'] if 'concept_count' in analysis else 'the'} key concepts..."
        chain.add_step("reasoning", query, reasoning)

        # Step 5: Conclusion
        conclusion = (
            f"Comprehensive analysis of '{query}' suggests multiple interpretations."
        )
        chain.add_conclusion(conclusion)

        return chain.to_dict()

    def get_chain(
        self, chain_id: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any] | None:
        if self.store is not None:
            with self.store.session() as connection:
                row = connection.execute(
                    "SELECT * FROM g25_reasoning_chains WHERE id=? AND project=? AND owner=?",
                    (chain_id, project, owner),
                ).fetchone()
            return (
                {
                    **self._chain_from_row(row).to_dict(),
                    "project": project,
                    "owner": owner,
                }
                if row
                else None
            )
        with self._lock:
            chain = self.chains.get(chain_id)
            if chain is None or self.chain_metadata.get(chain_id) != {
                "project": project,
                "owner": owner,
            }:
                return None
            return {**chain.to_dict(), "project": project, "owner": owner}

    def list_chains(
        self, project: str = "default", owner: str = "default"
    ) -> list[dict[str, Any]]:
        if self.store is not None:
            with self.store.session() as connection:
                rows = connection.execute(
                    "SELECT * FROM g25_reasoning_chains WHERE project=? AND owner=? ORDER BY rowid DESC",
                    (project, owner),
                )
                return [
                    {
                        **self._chain_from_row(row).to_dict(),
                        "project": project,
                        "owner": owner,
                    }
                    for row in rows
                ]
        with self._lock:
            return [
                {**chain.to_dict(), "project": project, "owner": owner}
                for chain_id, chain in self.chains.items()
                if self.chain_metadata.get(chain_id)
                == {"project": project, "owner": owner}
            ]

    def store_memory(self, key: str, value: Any) -> None:
        """Store in long-term memory."""
        with self._lock:
            self.memory_store[key] = value
        logger.info(f"Stored memory: {key}")

    def retrieve_memory(self, key: str) -> Any | None:
        """Retrieve from memory."""
        with self._lock:
            return self.memory_store.get(key)

    def create_chain(
        self, topic: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Alias: create_reasoning_chain (for route compatibility)."""
        return self.create_reasoning_chain(topic, project, owner)

    def analyze_semantics(
        self, text: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Alias: analyze_semantically (for route compatibility)."""
        return self.analyze_semantically(text)

    def get_reasoning_stats(self) -> dict[str, Any]:
        """Return service-wide statistics for internal callers."""
        with self._lock:
            memory_items = len(self.memory_store)
            if self.store is None:
                total_steps = sum(len(chain.steps) for chain in self.chains.values())
                chain_count = len(self.chains)
            else:
                total_steps = chain_count = 0
                with self.store.session() as connection:
                    for row in connection.execute(
                        "SELECT steps_json FROM g25_reasoning_chains"
                    ):
                        steps = json.loads(row["steps_json"])
                        if not isinstance(steps, list):
                            raise ValueError(
                                "Reasoning chain state has an invalid shape."
                            )
                        total_steps += len(steps)
                        chain_count += 1
        return {
            "total_chains": chain_count,
            "total_steps": total_steps,
            "avg_chain_depth": total_steps / max(chain_count, 1),
            "memory_items": memory_items,
        }
