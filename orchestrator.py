# import libraries

from typing_extensions import TypedDict, Optional
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage

class PipelineState(TypedDict):

    # ── Input ──────────────────────────────────────────────
    topic:              str
    messages:           Annotated[List[BaseMessage], add_messages]

    # ── Router output ──────────────────────────────────────
    content_type:       Optional[str]
    # "technical"  → deep, detailed, code examples
    # "marketing"  → persuasive, benefits focused
    # "simple"     → short, beginner friendly

    # ── Research output ────────────────────────────────────
    research:           Optional[str]
    research_quality:   Optional[int]
    research_attempts:  Optional[int]

    # ── Writer output ──────────────────────────────────────
    draft:              Optional[str]
    quality_score:      Optional[int]
    write_attempts:     Optional[int]

    # ── Human review ───────────────────────────────────────
    human_decision:     Optional[str]
    # "approved"           → go to editor
    # "changes_requested"  → go back to writer
    human_feedback:     Optional[str]

    # ── Editor output ──────────────────────────────────────
    final_post:         Optional[str]

    # ── Pipeline control ───────────────────────────────────
    error:              Optional[str]
    failed:             Optional[bool]


def get_initial_state(topic: str) -> PipelineState:
    """Returns clean initial state for pipeline."""
    return PipelineState(
        topic=topic,
        messages=[],
        content_type=None,
        research=None,
        research_quality=None,
        research_attempts=0,
        draft=None,
        quality_score=None,
        write_attempts=0,
        human_decision=None,
        human_feedback=None,
        final_post=None,
        error=None,
        failed=False
    )