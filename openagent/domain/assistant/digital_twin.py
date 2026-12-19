"""Digital Twin — Personal Operating Memory and Predictive Intelligence.

The Digital Twin continuously learns from every user interaction and builds a
living model of the user: their preferences, behaviour patterns, goals,
communication style, and predicted next actions.

Key subsystems
--------------
* **Profile** — persistent user model: interests, style, preferred hours, tools.
* **Interaction recorder** — every chat, task, search, and file-open is recorded.
* **Preference learner** — derives and updates weighted preferences from interactions.
* **Behaviour analyser** — detects usage patterns (peak hours, frequent topics, etc.).
* **Intent predictor** — suggests the most likely next action given current context.
* **Proactive engine** — surfaces time-sensitive suggestions before the user asks.
* **Memory consolidator** — periodically compresses episodic memory into semantic facts.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone, timedelta
from typing import Any
from uuid import uuid4

from openagent.infrastructure.persistence.models import utc_now
from openagent.infrastructure.persistence.retention import keep_newest
from openagent.infrastructure.persistence.storage import OpenAgentStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MAX_PREDICTIONS_PER_PROJECT = 1000
MAX_INTERACTIONS_PER_PROJECT = 5000
_OWNER_SEP = chr(31)


def _scoped(method):
    """Map the ``project`` keyword onto the owner-scoped storage key.

    With no owner the stored key is the plain project (legacy behaviour).
    The scoping is idempotent so methods may call each other freely.
    """

    @functools.wraps(method)
    def wrapper(self, *args, project: str = "default", **kwargs):
        result = method(self, *args, project=self._key(project), **kwargs)
        return self._plain(result)

    return wrapper


def _hour_bin(iso: str) -> int:
    """Return the hour-of-day (0-23) for an ISO timestamp."""
    try:
        return datetime.fromisoformat(iso).hour
    except ValueError:
        return 12


def _day_of_week(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%A")
    except ValueError:
        return "Unknown"


def _extract_topics(text: str) -> list[str]:
    """Extract key topic words from free text (stopword-filtered)."""
    STOP = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "it",
        "its",
        "this",
        "that",
        "i",
        "you",
        "we",
        "they",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "be",
        "do",
        "have",
        "has",
        "had",
        "not",
        "can",
        "will",
        "would",
        "could",
        "should",
        "please",
        "help",
        "what",
        "how",
        "when",
        "where",
        "why",
        "who",
    }
    words = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return [w for w in words if w not in STOP][:20]


# ---------------------------------------------------------------------------
# DigitalTwin
# ---------------------------------------------------------------------------


class DigitalTwin:
    """Personal operating memory — learns from every interaction."""

    def __init__(self, store: OpenAgentStore, owner: str = "") -> None:
        self.store = store
        self.owner = str(owner or "").replace(_OWNER_SEP, "")
        self.initialize()

    def for_owner(self, owner: str) -> "DigitalTwin":
        """Return a view of the same store scoped to one account owner."""
        return DigitalTwin(self.store, owner)

    def _key(self, project: str) -> str:
        project = str(project)
        if not self.owner:
            return project
        prefix = f"{self.owner}{_OWNER_SEP}"
        return project if project.startswith(prefix) else prefix + project

    def _plain(self, value: Any) -> Any:
        if not self.owner:
            return value
        prefix = f"{self.owner}{_OWNER_SEP}"
        if isinstance(value, dict):
            return {
                k: (
                    v[len(prefix) :]
                    if k == "project" and isinstance(v, str) and v.startswith(prefix)
                    else self._plain(v)
                    if isinstance(v, (dict, list))
                    else v
                )
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._plain(v) for v in value]
        return value

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self.store.initialize()

    # ------------------------------------------------------------------
    # Profile management
    # ------------------------------------------------------------------

    @_scoped
    def get_profile(self, *, project: str = "default") -> dict[str, Any]:
        """Return the digital twin profile for a project, creating it if needed."""
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,profile_json,version,created_at,updated_at FROM twin_profiles WHERE project=?",
                (project,),
            ).fetchone()
        if not row:
            return self._create_profile(project)
        return {
            "id": row[0],
            "project": project,
            "profile": json.loads(row[1] or "{}"),
            "version": row[2],
            "created_at": row[3],
            "updated_at": row[4],
        }

    def _create_profile(self, project: str) -> dict[str, Any]:
        now = utc_now()
        profile_id = hashlib.md5(f"twin-{project}".encode()).hexdigest()
        default_profile: dict[str, Any] = {
            "name": "User",
            "preferred_language": "en",
            "preferred_hours": {"start": 9, "end": 18},
            "communication_style": "balanced",
            "expertise_areas": [],
            "interests": [],
            "work_mode": "deep-focus",
            "model_preference": "local",
            "privacy_level": "strict",
        }
        with self.store.session() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO twin_profiles VALUES(?,?,?,?,?,?)",
                (profile_id, project, json.dumps(default_profile), 1, now, now),
            )
        # Read the winning row if another writer created it first.
        return self.get_profile(project=project)

    @_scoped
    def update_profile(
        self, updates: dict[str, Any], *, project: str = "default"
    ) -> dict[str, Any]:
        """Update profile attributes with versioning.

        Note: For future enhancement (G10), fact/profile field changes should
        track their source: inferred from interactions, explicitly set by user,
        imported from external source, etc. This would enable retraction and
        edit lineage tracking when sources change.

        Current implementation versions the entire profile but does not track
        individual field provenance. Future enhancement should add:
        - fact_sources table mapping profile.field -> source metadata
        - Change history per field with source attribution
        - Retraction capability when source becomes invalid
        """
        self.get_profile(project=project)
        now = utc_now()
        with self.store.session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT profile_json FROM twin_profiles WHERE project=?", (project,)
            ).fetchone()
            if row is None:
                raise KeyError("Profile not found.")
            profile = json.loads(row[0] or "{}")
            profile.update(updates)
            conn.execute(
                "UPDATE twin_profiles SET profile_json=?, version=version+1, updated_at=? WHERE project=?",
                (json.dumps(profile), now, project),
            )
        return self.get_profile(project=project)

    # ------------------------------------------------------------------
    # Interaction recording
    # ------------------------------------------------------------------

    @_scoped
    def record_interaction(
        self,
        kind: str,
        content: str = "",
        *,
        project: str = "default",
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a user interaction and update learned preferences."""
        now = utc_now()
        interaction_id = uuid4().hex
        topics = _extract_topics(content)
        hour = _hour_bin(now)
        dow = _day_of_week(now)
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO twin_interactions VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    interaction_id,
                    project,
                    kind,
                    content[:1000],
                    json.dumps(topics),
                    hour,
                    dow,
                    json.dumps(context or {}),
                    now,
                ),
            )
            # Episodic rows are bounded: keep only the newest per project.
            keep_newest(
                conn,
                "twin_interactions",
                {"project": project},
                MAX_INTERACTIONS_PER_PROJECT,
            )
        # Update topic preferences
        self._update_topic_weights(topics, kind=kind, project=project)
        return {"id": interaction_id, "kind": kind, "topics": topics}

    @_scoped
    def list_sources(
        self, *, project: str = "default", limit: int = 100
    ) -> list[dict[str, Any]]:
        """List interaction provenance and the inferred preference signals it supplied.

        The association is deliberately narrow: a signal is shown only when the
        topic extractor recorded it on this interaction and the preference
        learner currently has the corresponding project-scoped topic entry.
        Captured interaction text and context are never returned.
        """
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT id, kind, topics_json, created_at FROM twin_interactions "
                "WHERE project=? ORDER BY created_at DESC LIMIT ?",
                (project, max(1, min(int(limit), 500))),
            ).fetchall()
            preference_rows = connection.execute(
                "SELECT key, value, weight, source FROM twin_preferences "
                "WHERE project=? AND category='topic'",
                (project,),
            ).fetchall()
        preferences = {
            str(row[0]): {
                "value": str(row[1]),
                "weight": float(row[2]),
                "source": str(row[3]),
            }
            for row in preference_rows
        }
        result = []
        for row in rows:
            try:
                topics = json.loads(row[2] or "[]")
            except json.JSONDecodeError:
                topics = []
            safe_topics = [str(topic) for topic in topics if isinstance(topic, str)]
            signals = [
                {
                    "category": "topic",
                    "key": topic,
                    "value": preferences[topic]["value"],
                    "relationship": "topic signal supplied to the preference learner",
                }
                for topic in safe_topics
                if topic in preferences and preferences[topic]["source"] == "inferred"
            ]
            result.append(
                {
                    "id": row[0],
                    "kind": row[1],
                    "topics": safe_topics,
                    "preference_signals": signals,
                    "created_at": row[3],
                }
            )
        return result

    @_scoped
    def preference_sources(
        self, key: str, *, project: str = "default", limit: int = 50
    ) -> dict[str, Any] | None:
        """Which interactions taught the learner a topic preference, newest first.

        Answers "why does the twin think I like this?": the preference itself
        plus the interactions whose extracted topics include it. Only ids,
        kinds and times are returned; the captured text and context never are.
        Returns None when the project has no such preference.
        """
        key = str(key).strip()
        if not key:
            raise ValueError("preference key is required")
        bounded = max(1, min(int(limit), 200))
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT key, value, weight, source FROM twin_preferences "
                "WHERE project=? AND category='topic' AND key=?",
                (project, key),
            ).fetchone()
            if row is None:
                return None
            interactions = connection.execute(
                "SELECT id, kind, topics_json, created_at FROM twin_interactions "
                "WHERE project=? ORDER BY created_at DESC LIMIT 500",
                (project,),
            ).fetchall()
        supplying = []
        for item in interactions:
            try:
                topics = json.loads(item[2] or "[]")
            except json.JSONDecodeError:
                continue
            if key in [topic for topic in topics if isinstance(topic, str)]:
                supplying.append(
                    {"id": item[0], "kind": item[1], "created_at": item[3]}
                )
        return {
            "preference": {
                "key": row[0],
                "value": str(row[1]),
                "weight": float(row[2]),
                "source": str(row[3]),
            },
            "sources": supplying[:bounded],
            "source_count": len(supplying),
            "searched_interactions": len(interactions),
        }

    def _update_topic_weights(
        self, topics: list[str], *, kind: str, project: str
    ) -> None:
        now = utc_now()
        weight_boost = 1.5 if kind in ("chat", "research", "search") else 1.0
        with self.store.session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for topic in topics:
                existing = conn.execute(
                    "SELECT id, weight FROM twin_preferences WHERE project=? AND category='topic' AND key=?",
                    (project, topic),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE twin_preferences SET weight=?, updated_at=? WHERE id=?",
                        (min(10.0, existing[1] + weight_boost * 0.1), now, existing[0]),
                    )
                else:
                    pref_id = hashlib.md5(
                        f"topic-{project}-{topic}".encode()
                    ).hexdigest()
                    conn.execute(
                        "INSERT INTO twin_preferences VALUES(?,?,?,?,?,?,?,?,?)",
                        (
                            pref_id,
                            project,
                            "topic",
                            topic,
                            topic,
                            weight_boost,
                            "inferred",
                            now,
                            now,
                        ),
                    )

    @_scoped
    def analyse_patterns(self, *, project: str = "default") -> dict[str, Any]:
        """Analyse interaction history and extract behaviour patterns."""
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT kind, hour_of_day, day_of_week, topics_json, created_at "
                "FROM twin_interactions WHERE project=? ORDER BY created_at DESC LIMIT 500",
                (project,),
            ).fetchall()

        if not rows:
            return {
                "patterns": [],
                "peak_hours": [],
                "top_topics": [],
                "activity_by_day": {},
            }

        hour_counter: Counter[int] = Counter()
        day_counter: Counter[str] = Counter()
        topic_counter: Counter[str] = Counter()
        kind_counter: Counter[str] = Counter()

        for row in rows:
            kind_counter[row[0]] += 1
            hour_counter[row[1]] += 1
            day_counter[row[2]] += 1
            try:
                topics = json.loads(row[3] or "[]")
                topic_counter.update(topics)
            except json.JSONDecodeError:
                pass

        peak_hours = [h for h, _ in hour_counter.most_common(3)]
        top_topics = [t for t, _ in topic_counter.most_common(10)]
        activity_by_day = dict(day_counter.most_common())

        patterns = []
        if peak_hours:
            patterns.append(
                {
                    "type": "peak_hours",
                    "description": f"Most active at hours {peak_hours}",
                    "data": peak_hours,
                }
            )
        if top_topics:
            patterns.append(
                {
                    "type": "top_topics",
                    "description": f"Frequent topics: {', '.join(top_topics[:5])}",
                    "data": top_topics,
                }
            )
        dominant_kind = kind_counter.most_common(1)[0][0] if kind_counter else "chat"
        patterns.append(
            {
                "type": "dominant_activity",
                "description": f"Primary activity: {dominant_kind}",
                "data": dict(kind_counter.most_common(5)),
            }
        )

        # Persist patterns
        now = utc_now()
        pattern_id = hashlib.md5(f"pattern-{project}-{now[:10]}".encode()).hexdigest()
        with self.store.session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO twin_patterns VALUES(?,?,?,?,?,?,?)",
                (
                    pattern_id,
                    project,
                    "behaviour_snapshot",
                    json.dumps(
                        {
                            "peak_hours": peak_hours,
                            "top_topics": top_topics,
                            "activity_by_day": activity_by_day,
                        }
                    ),
                    0.8,
                    now,
                    now,
                ),
            )

        return {
            "patterns": patterns,
            "peak_hours": peak_hours,
            "top_topics": top_topics,
            "activity_by_day": activity_by_day,
            "total_interactions": len(rows),
        }

    # ------------------------------------------------------------------
    # Intent prediction
    # ------------------------------------------------------------------

    @_scoped
    def predict_intent(
        self, context_text: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Predict the most likely user intent given the current context text."""
        topics = _extract_topics(context_text)
        # Get user top preferences
        with self.store.session() as conn:
            pref_rows = conn.execute(
                "SELECT key, weight FROM twin_preferences "
                "WHERE project=? AND category='topic' ORDER BY weight DESC LIMIT 20",
                (project,),
            ).fetchall()
            recent_rows = conn.execute(
                "SELECT kind, topics_json FROM twin_interactions "
                "WHERE project=? ORDER BY created_at DESC LIMIT 10",
                (project,),
            ).fetchall()

        pref_weights = {r[0]: r[1] for r in pref_rows}
        recent_kinds: list[str] = []
        recent_topics: list[str] = []
        for row in recent_rows:
            recent_kinds.append(row[0])
            try:
                recent_topics.extend(json.loads(row[1] or "[]"))
            except json.JSONDecodeError:
                pass

        # Score possible intents
        intent_scores: dict[str, float] = {
            "search_knowledge": 0.0,
            "start_chat": 0.1,
            "create_task": 0.0,
            "run_research": 0.0,
            "write_document": 0.0,
            "run_workflow": 0.0,
            "check_calendar": 0.0,
        }
        query_words = {"what", "how", "why", "explain", "find", "search", "show"}
        task_words = {"create", "make", "add", "new", "build", "todo", "task", "plan"}
        research_words = {
            "research",
            "investigate",
            "analyze",
            "analyse",
            "deep",
            "study",
        }
        doc_words = {"write", "draft", "compose", "document", "article", "report"}
        cal_words = {
            "schedule",
            "meeting",
            "calendar",
            "appointment",
            "when",
            "time",
            "date",
        }

        context_words = set(re.findall(r"\b[\w']+\b", context_text.casefold()))
        for word in query_words:
            if word in context_words:
                intent_scores["search_knowledge"] += 1.5
                intent_scores["start_chat"] += 0.5
        for word in task_words:
            if word in context_words:
                intent_scores["create_task"] += 1.5
        for word in research_words:
            if word in context_words:
                intent_scores["run_research"] += 2.0
        for word in doc_words:
            if word in context_words:
                intent_scores["write_document"] += 1.5
        for word in cal_words:
            if word in context_words:
                intent_scores["check_calendar"] += 1.5

        # Boost by user preferences
        topic_overlap = sum(pref_weights.get(t, 0) for t in topics)
        if topic_overlap > 0:
            intent_scores["search_knowledge"] += min(topic_overlap * 0.2, 2.0)

        # Recency bias
        if recent_kinds:
            last_kind = recent_kinds[0]
            boost_map = {
                "chat": "start_chat",
                "search": "search_knowledge",
                "research": "run_research",
                "task": "create_task",
                "workflow": "run_workflow",
            }
            mapped = boost_map.get(last_kind)
            if mapped:
                intent_scores[mapped] += 0.5

        # Normalize
        total = sum(intent_scores.values()) or 1.0
        normalized = {k: round(v / total, 3) for k, v in intent_scores.items()}
        top_intent = max(normalized, key=lambda k: normalized[k])
        confidence = normalized[top_intent]

        # Store prediction
        now = utc_now()
        pred_id = uuid4().hex
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO twin_predictions VALUES(?,?,?,?,?,?,?,?)",
                (
                    pred_id,
                    project,
                    "intent",
                    top_intent,
                    confidence,
                    json.dumps({"topics": topics, "scores": normalized}),
                    0,
                    now,
                ),
            )
            # Predictions are scratch data; keep only the newest ones per project.
            keep_newest(
                conn,
                "twin_predictions",
                {"project": project},
                MAX_PREDICTIONS_PER_PROJECT,
            )

        return {
            "predicted_intent": top_intent,
            "confidence": confidence,
            "all_scores": normalized,
            "context_topics": topics,
        }

    # ------------------------------------------------------------------
    # Proactive suggestions
    # ------------------------------------------------------------------

    @_scoped
    def generate_proactive_suggestions(
        self, *, project: str = "default"
    ) -> list[dict[str, Any]]:
        """Return a list of proactive suggestions based on user state."""
        now = datetime.now(timezone.utc)
        hour = now.hour
        suggestions: list[dict[str, Any]] = []

        patterns = self.analyse_patterns(project=project)
        peak_hours = patterns.get("peak_hours", [])
        top_topics = patterns.get("top_topics", [])

        # Morning brief
        if 7 <= hour <= 9:
            suggestions.append(
                {
                    "type": "morning_brief",
                    "title": "Good morning — daily brief ready",
                    "description": "Review your tasks, calendar, and overnight messages.",
                    "action": "open_daily_brief",
                    "priority": "high",
                }
            )

        # Peak productivity window
        if peak_hours and hour in peak_hours:
            suggestions.append(
                {
                    "type": "focus_time",
                    "title": "Peak focus window detected",
                    "description": "This is typically your most productive time. Consider deep work.",
                    "action": "start_focus_session",
                    "priority": "medium",
                }
            )

        # Topic-based suggestions
        for topic in top_topics[:3]:
            suggestions.append(
                {
                    "type": "knowledge_gap",
                    "title": f"Continue exploring: {topic}",
                    "description": f"Based on your interests, you may want to research more about {topic}.",
                    "action": "run_research",
                    "query": topic,
                    "priority": "low",
                }
            )

        # EOD wrap-up
        if 16 <= hour <= 18:
            suggestions.append(
                {
                    "type": "end_of_day",
                    "title": "End-of-day wrap-up",
                    "description": "Review completed tasks and plan for tomorrow.",
                    "action": "daily_review",
                    "priority": "medium",
                }
            )

        return suggestions[:8]

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------

    @_scoped
    def create_goal(
        self,
        title: str,
        *,
        project: str = "default",
        description: str = "",
        target_date: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        goal_id = uuid4().hex
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO twin_goals VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    goal_id,
                    project,
                    title,
                    description,
                    target_date,
                    "active",
                    0.0,
                    "{}",
                    now,
                    now,
                ),
            )
        return self.get_goal(goal_id)

    def get_goal(self, goal_id: str) -> dict[str, Any]:
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,project,title,description,target_date,status,progress,metadata_json,created_at,updated_at "
                "FROM twin_goals WHERE id=?",
                (goal_id,),
            ).fetchone()
        if not row or (
            self.owner and not str(row[1]).startswith(f"{self.owner}{_OWNER_SEP}")
        ):
            raise KeyError(f"Goal not found: {goal_id}")
        return self._plain(
            {
                "id": row[0],
                "project": row[1],
                "title": row[2],
                "description": row[3],
                "target_date": row[4],
                "status": row[5],
                "progress": row[6],
                "metadata": json.loads(row[7] or "{}"),
                "created_at": row[8],
                "updated_at": row[9],
            }
        )

    @_scoped
    def list_goals(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id,project,title,description,target_date,status,progress,metadata_json,created_at,updated_at "
                "FROM twin_goals WHERE project=? ORDER BY created_at DESC",
                (project,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "project": r[1],
                "title": r[2],
                "description": r[3],
                "target_date": r[4],
                "status": r[5],
                "progress": r[6],
                "metadata": json.loads(r[7] or "{}"),
                "created_at": r[8],
                "updated_at": r[9],
            }
            for r in rows
        ]

    def update_goal_progress(
        self, goal_id: str, progress: float, *, status: str = ""
    ) -> dict[str, Any]:
        self.get_goal(goal_id)  # raises KeyError for another owner's goal
        now = utc_now()
        progress = max(0.0, min(1.0, progress))
        with self.store.session() as conn:
            conn.execute(
                "UPDATE twin_goals SET progress=?, updated_at=? WHERE id=?",
                (progress, now, goal_id),
            )
            if status:
                conn.execute(
                    "UPDATE twin_goals SET status=?, updated_at=? WHERE id=?",
                    (status, now, goal_id),
                )
        return self.get_goal(goal_id)

    # ------------------------------------------------------------------
    # Memory consolidation
    # ------------------------------------------------------------------

    @_scoped
    def consolidate_memory(self, *, project: str = "default") -> dict[str, Any]:
        """Compress old episodic interactions into summary facts."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT kind, topics_json FROM twin_interactions "
                "WHERE project=? AND created_at < ? LIMIT 500",
                (project, cutoff),
            ).fetchall()
        if not rows:
            return {"consolidated": 0, "facts": []}

        topic_counter: Counter[str] = Counter()
        kind_counter: Counter[str] = Counter()
        for row in rows:
            kind_counter[row[0]] += 1
            try:
                topic_counter.update(json.loads(row[1] or "[]"))
            except json.JSONDecodeError:
                pass

        facts = [
            f"Frequently discussed: {', '.join(t for t, _ in topic_counter.most_common(5))}",
            f"Primary activities: {', '.join(k for k, _ in kind_counter.most_common(3))}",
        ]

        # Update profile with consolidated facts
        self.update_profile(
            {
                "consolidated_interests": [t for t, _ in topic_counter.most_common(10)],
                "consolidated_activities": dict(kind_counter.most_common()),
            },
            project=project,
        )

        return {"consolidated": len(rows), "facts": facts}

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @_scoped
    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as conn:
            n_interactions = conn.execute(
                "SELECT COUNT(*) FROM twin_interactions WHERE project=?", (project,)
            ).fetchone()[0]
            n_prefs = conn.execute(
                "SELECT COUNT(*) FROM twin_preferences WHERE project=?", (project,)
            ).fetchone()[0]
            n_goals = conn.execute(
                "SELECT COUNT(*) FROM twin_goals WHERE project=? AND status='active'",
                (project,),
            ).fetchone()[0]
            n_predictions = conn.execute(
                "SELECT COUNT(*) FROM twin_predictions WHERE project=?", (project,)
            ).fetchone()[0]
        return {
            "interactions_recorded": n_interactions,
            "preferences_learned": n_prefs,
            "active_goals": n_goals,
            "predictions_made": n_predictions,
            "project": project,
            "features": [
                "profile-management",
                "interaction-recording",
                "preference-learning",
                "behaviour-analysis",
                "intent-prediction",
                "proactive-suggestions",
                "goal-tracking",
                "memory-consolidation",
                "long-horizon-planning",
            ],
        }
