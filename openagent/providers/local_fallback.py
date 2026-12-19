"""Local deterministic fallback helpers."""

import hashlib


def local_assistant_response(user_message: str, system_context: str = "") -> str:
    prompt = user_message.strip()
    if not prompt:
        return (
            "Tell me what you want to build, debug, research, summarize, or plan.\n\n"
            "No local model server answered yet. Use Developer > Download Chat Model to pull the default Ollama model."
        )

    lower = prompt.lower()
    fallback_note = "\n\nOffline fallback: no local model answered this request. If a model is installed it may still be busy, so send it again; if none is, use Developer > Download Chat Model, then keep provider on Auto."

    greetings = {"hi", "hello", "hey", "salam", "assalamualaikum", "asalamualaikum"}
    if lower in greetings or lower.startswith(("hi ", "hello ", "hey ")):
        return (
            "Hi. I am ready in the local workspace.\n\n"
            "You can ask me to draft, code, research, summarize, plan a workflow, inspect memory, or prepare an action with approval."
            + fallback_note
        )

    if any(word in lower for word in ["joke", "make me laugh", "funny"]):
        return (
            "Here is one:\n\n"
            "Why did the local AI refuse to gossip? Because it was trained to keep everything on-device.\n\n"
            "I can do better once a local model is pulled and running." + fallback_note
        )

    if any(
        word in lower
        for word in [
            "research",
            "investigate",
            "source",
            "find out",
            "compare",
            "analyze",
        ]
    ):
        return (
            f"Research plan for: {prompt}\n\n"
            "1. Define the exact question, assumptions, and success criteria.\n"
            "2. Search local knowledge first, then request explicit approval before any external source lookup.\n"
            "3. Capture source notes with dates, authors, and reliability signals.\n"
            "4. Synthesize findings into claims, evidence, uncertainties, and next actions.\n"
            "5. Save the final report and audit trail inside the project workspace.\n\n"
            "Use the Deep Research tab when you want this run as a structured research job."
            + fallback_note
        )

    if any(
        word in lower
        for word in [
            "code",
            "bug",
            "error",
            "traceback",
            "function",
            "python",
            "javascript",
            "typescript",
            "test",
        ]
    ):
        return (
            f"Code task understood: {prompt}\n\n"
            "Suggested local workflow:\n"
            "1. Reproduce the issue or define the expected behavior.\n"
            "2. Inspect the smallest relevant files and tests.\n"
            "3. Make a scoped change, preserving user edits.\n"
            "4. Run focused tests first, then the broader suite when the change touches shared behavior.\n"
            "5. Record the important outcome in audit/memory if it changes project behavior."
            + fallback_note
        )

    if any(word in lower for word in ["summarize", "summary", "brief", "extract"]):
        return (
            f"Summary target: {prompt}\n\n"
            "I can turn this into a concise brief with: key points, decisions, open questions, risks, and next actions. "
            "Paste the source text or point me to the local document/workspace item to summarize."
            + fallback_note
        )

    if any(word in lower for word in ["plan", "roadmap", "steps", "todo", "milestone"]):
        return (
            f"Plan for: {prompt}\n\n"
            "1. Clarify the final outcome and the non-negotiable constraints.\n"
            "2. Break it into runnable stages with visible checkpoints.\n"
            "3. Put risky or uncertain work early.\n"
            "4. Add verification for each stage.\n"
            "5. Keep privacy boundaries explicit for every action that can leave the local system."
            + fallback_note
        )

    return (
        f"I do not have a local model server online yet, but I can still route this request: {prompt}\n\n"
        "For real model responses, open Developer and click Download Chat Model. After Ollama has the model, keep Chat provider on Auto."
        + fallback_note
    )


def local_hash_embedding(text: str, *, dimensions: int) -> list[float]:
    values = [0.0 for _ in range(dimensions)]
    tokens = text.lower().split()
    for token in tokens or [text]:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for index, byte in enumerate(digest):
            bucket = index % dimensions
            values[bucket] += (byte - 127.5) / 127.5
    magnitude = sum(value * value for value in values) ** 0.5 or 1.0
    return [round(value / magnitude, 6) for value in values]
