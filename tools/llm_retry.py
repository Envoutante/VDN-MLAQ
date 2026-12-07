"""Retry policy for streamed LLM calls (added 2026-12-03).

On 2026-12-02 the endpoint returned many streamed replies that ended with no content and no finish_reason
(89% of replies for 15 minutes, about 10% for hours after). The old client retried only when the call raised,
so it took '' as the model's answer. Healthy replies on this endpoint always end with finish_reason 'stop'
(the C² critic logs of 11/28-11/29: 404 of 406 replies; the other 2 were this failure).

A streamed reply is now a transport failure when it has no finish_reason, or has no content and a finish_reason
other than 'length'. A transport failure is retried like an exception, after a wait; the waits add up to about
32 minutes, enough to ride out an outage like the 15-minute one on 12/02. Every retry prints one
'[llm-retry]' line; running out of attempts prints '[llm-retry] GAVE UP' and the caller keeps the last reply.
"""
import time

RETRY_WAITS = (5, 10, 20, 40, 60, 120, 180, 300, 300, 300, 300, 300)  # seconds: 13 attempts, 1935 s of waiting


def stream_failed(response, finish_reason):
    """Why a finished stream counts as a transport failure, or None if it is a usable reply."""
    if finish_reason is None:
        return f'stream ended without finish_reason ({len(response)} chars)'
    if not response.strip() and finish_reason != 'length':
        return f'empty content (finish_reason={finish_reason})'
    return None


def wait_before_retry(attempt, reason, elapsed, sleep_fn=time.sleep):
    """Attempt `attempt` (from 0) failed: sleep and return True, or return False when no attempts are left."""
    if attempt >= len(RETRY_WAITS):
        print(f'[llm-retry] GAVE UP after {attempt + 1} attempts: {reason}', flush=True)
        return False
    wait = RETRY_WAITS[attempt]
    print(f'[llm-retry] attempt {attempt + 1} failed after {elapsed:.1f}s: {reason}; retrying in {wait}s', flush=True)
    sleep_fn(wait)
    return True
