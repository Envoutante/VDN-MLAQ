"""Per-model request parameters for the LLM API.

Reasoning models served at the configured endpoint (e.g. gpt-6.1-sol) reject
temperature != 1 on most backends, reject max_tokens (use
max_completion_tokens) and need a reasoning effort. Other models keep the
original MLAQ settings unchanged.
"""
import os

# 推理模型：接口只稳定接受默认 temperature=1，需指定推理强度
REASONING_MODELS = {"gpt-6.1-sol"}
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
DEFAULT_REASONING_EFFORT = "low"   # 该接口支持的最低档


def reasoning_effort():
    effort = os.environ.get("LLM_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
    if effort not in REASONING_EFFORTS:
        raise ValueError(f"LLM_REASONING_EFFORT must be one of {REASONING_EFFORTS}, got {effort!r}")
    return effort


def request_kwargs(model, *, temperature, max_tokens=None):
    """Sampling arguments for one chat completion request."""
    if model in REASONING_MODELS:
        kwargs = {"reasoning_effort": reasoning_effort()}
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max_tokens
        return kwargs
    kwargs = {"temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return kwargs
