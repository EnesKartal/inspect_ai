"""max_tokens defaults for Claude models.

Anthropic requires `max_tokens`, so providers that reach Claude choose one
when the user doesn't: a base, raised by the reasoning effort so thinking
doesn't crowd out the reply.
"""

from .util import (
    is_claude_3_5_model,
    is_claude_3_7_model,
    is_claude_3_model,
    is_claude_4_model,
    is_claude_4_x_model,
    is_claude_5_model,
    is_claude_frontier_model,
    is_claude_latest_model,
)

ANTHROPIC_MAX_TOKENS = 32000
"""Default max_tokens for Claude models (other than Claude 3 and 3.5)."""

ANTHROPIC_EFFORT_MAX_TOKENS = {
    "low": 4096,
    "medium": 10000,
    "high": 16000,
    "xhigh": 32000,
    "max": 32000,
}
"""Tokens added to the default for each reasoning effort."""

ANTHROPIC_HIGH_EFFORT_MAX_TOKENS = 64000
"""Minimum max_tokens at xhigh/max effort (Anthropic's migration guide)."""


def anthropic_effort_max_tokens(effort: str | None) -> int:
    """Tokens added to the default max_tokens for thinking at `effort`.

    Takes Inspect's `reasoning_effort` values: `minimal` counts as `low`, and
    `none` (or no effort) adds nothing.
    """
    if effort == "minimal":
        effort = "low"
    return ANTHROPIC_EFFORT_MAX_TOKENS.get(effort or "", 0)


def anthropic_default_max_tokens(model_family: str) -> int:
    """Default max_tokens for a Claude model before any reasoning allowance.

    Claude 3.0 maxes out at 4k output tokens and Claude 3.5 at 8k, so they get
    4k; every later model gets `ANTHROPIC_MAX_TOKENS`.
    """
    if is_claude_3_model(model_family) or is_claude_3_5_model(model_family):
        return 4096
    return ANTHROPIC_MAX_TOKENS


def anthropic_max_tokens_for_config(
    model_family: str,
    *,
    base: int,
    thinking_effort: str | None,
    thinking_tokens: int | None,
    effort: str | None,
) -> int:
    """Default max_tokens for a Claude request, sized for its reasoning.

    Args:
        model_family: Claude model name (any provider's id form).
        base: max_tokens before the reasoning allowance (see
            `anthropic_default_max_tokens`).
        thinking_effort: Adaptive thinking effort sent with the request, if any.
        thinking_tokens: `budget_tokens` for extended thinking, if any.
        effort: The request's `effort` setting, if any.
    """
    max_tokens = base
    if thinking_effort is not None:
        # xhigh/max sized to reach the migration-guide floor of 64k
        # on top of the 32k base for thinking models.
        max_tokens += anthropic_effort_max_tokens(thinking_effort)
    elif thinking_tokens is not None:
        max_tokens += thinking_tokens

    # migration-guide floor: xhigh/max effort wants >=64k max_tokens
    # (model caps below will still clamp on older models)
    if effort in ("xhigh", "max"):
        max_tokens = max(max_tokens, ANTHROPIC_HIGH_EFFORT_MAX_TOKENS)

    # apply caps after bumping for reasoning
    frontier = is_claude_frontier_model(model_family)
    claude_4 = is_claude_4_model(model_family)
    claude_4_opus = claude_4 and "opus" in model_family
    if frontier and claude_4_opus:
        # Opus 4.6+ (and future 4.x minor opus versions)
        return min(max_tokens, 128000)
    elif is_claude_5_model(model_family) or (
        is_claude_latest_model(model_family) and not claude_4
    ):
        # Claude 5+ and future major versions: assume opus-class limits
        return min(max_tokens, 128000)
    elif is_claude_4_x_model(model_family, 5) or frontier:
        # All other 4.5 / 4.6+ non-opus models (incl. future 4.x minor versions)
        return min(max_tokens, 64000)
    elif claude_4_opus:
        return min(max_tokens, 32000)
    elif is_claude_3_7_model(model_family):
        return min(max_tokens, 128000)
    else:
        return min(max_tokens, 64000)
