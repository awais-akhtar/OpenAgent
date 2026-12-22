"""Q4_1 matrix converter; shares the publication path with Q4_0."""

from . import q4_1_expert
from .q4_0_conversion import publish_experts


def convert_experts(experts, output, *, hidden_size, intermediate_size, block_count=64):
    """Publish Q4_1 experts; see ``q4_0_conversion.publish_experts``."""
    return publish_experts(
        q4_1_expert,
        experts,
        output,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_count=block_count,
    )
