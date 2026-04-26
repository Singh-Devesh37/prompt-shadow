from __future__ import annotations

import logging
import time
from typing import Any

from prompt_shadow.comparison.base_scorer import ShadowPairDTO
from prompt_shadow.interceptor.prompt_substitution import hash_prompt, substitute_candidate_prompt

logger = logging.getLogger(__name__)


class ReplayResult:
    def __init__(self) -> None:
        self.replayed_pairs: list[str] = []   # pair_ids of stored replay rows
        self.first_divergence_turn: int | None = None
        self.stopped_early: bool = False


class IncrementalReplayEngine:
    """Sequentially replay all turns of a session using the candidate prompt.

    For each turn:
      1. Reconstruct the full conversation history, substituting the candidate
         system prompt and replacing prior assistant turns with previously
         replayed assistant responses (so divergence compounds naturally).
      2. Call the provider API.
      3. Compute BERTScore vs the original production response.
      4. If F1 < divergence_threshold, record divergence and stop.

    Prompt caching headers are set on the system message to exploit Anthropic's
    prefix caching — saves 50-80% of input tokens on shared-prefix turns.
    """

    def __init__(
        self,
        candidate_prompt: str,
        divergence_threshold: float = 0.80,
        bertscore_scorer: Any = None,   # BERTScoreScorer instance, injected for testability
    ) -> None:
        self._candidate_prompt = candidate_prompt
        self._candidate_hash = hash_prompt(candidate_prompt)
        self._threshold = divergence_threshold
        self._bertscore_scorer = bertscore_scorer

    async def run(self, session_id: str, provider_call: Any) -> ReplayResult:
        """Run the incremental replay for *session_id*.

        *provider_call* is a coroutine factory:
            async def provider_call(messages, model, **kwargs) -> dict
        It must return {"content": str, "prompt_tokens": int, "completion_tokens": int}.
        """
        from prompt_shadow.store.repository import get_session_turns, store_replay_pair

        turns = get_session_turns(session_id)
        if not turns:
            logger.debug("replay: no turns for session_id=%s", session_id)
            return ReplayResult()

        result = ReplayResult()
        # Accumulates candidate assistant responses as we replay each turn in order.
        replayed_assistant_responses: list[str] = []

        for turn in turns:
            turn_idx = turn.turn_index or 0
            pair_id = str(turn.id)
            payload: dict = turn.request_payload or {}
            original_messages: list[dict] = payload.get("messages", [])
            model: str = payload.get("model", "")
            production_hash = turn.production_prompt_hash

            # Build candidate messages: swap system prompt, patch prior assistant turns.
            candidate_messages = self._build_candidate_messages(
                original_messages, replayed_assistant_responses
            )

            t0 = time.monotonic()
            try:
                shadow_resp = await provider_call(candidate_messages, model)
            except Exception as exc:
                logger.warning(
                    "replay: provider call failed session=%s turn=%s: %s",
                    session_id, turn_idx, exc,
                )
                break

            latency_ms = int((time.monotonic() - t0) * 1000)
            candidate_content: str = shadow_resp.get("content", "")

            # Persist the replay pair so the sessions view can show it.
            replay_pair = store_replay_pair(
                session_id=session_id,
                turn_index=turn_idx,
                trigger_pair_id=pair_id,
                candidate_prompt_hash=self._candidate_hash,
                production_prompt_hash=production_hash,
                request_payload={"messages": candidate_messages, "model": model},
                production_response=turn.production_response,
                shadow_response={"content": candidate_content, **shadow_resp},
                shadow_latency_ms=latency_ms,
                shadow_prompt_tokens=shadow_resp.get("prompt_tokens"),
                shadow_completion_tokens=shadow_resp.get("completion_tokens"),
            )
            result.replayed_pairs.append(str(replay_pair.id))

            # Score this turn's candidate vs production.
            production_content: str = (turn.production_response or {}).get("content", "")
            diverged = await self._is_diverged(
                pair_id=str(replay_pair.id),
                production_content=production_content,
                candidate_content=candidate_content,
                model=model,
                session_id=session_id,
            )

            replayed_assistant_responses.append(candidate_content)

            if diverged:
                result.first_divergence_turn = turn_idx
                result.stopped_early = True
                logger.info(
                    "replay: divergence at session=%s turn=%s (threshold=%.2f)",
                    session_id, turn_idx, self._threshold,
                )
                break

        return result

    def _build_candidate_messages(
        self,
        original_messages: list[dict],
        replayed_responses: list[str],
    ) -> list[dict]:
        """Substitute candidate system prompt; patch assistant turns with replayed text.

        The system message gets an Anthropic cache_control header so the provider
        can cache the shared prefix across turns (50-80% token cost reduction).
        """
        candidate_messages = substitute_candidate_prompt(original_messages, self._candidate_prompt)

        # Mark system message for Anthropic prefix caching.
        for msg in candidate_messages:
            if msg.get("role") == "system":
                msg["cache_control"] = {"type": "ephemeral"}
                break

        # Replace assistant messages in order with previously replayed responses.
        assistant_counter = 0
        result = []
        for msg in candidate_messages:
            if msg.get("role") == "assistant" and assistant_counter < len(replayed_responses):
                result.append({**msg, "content": replayed_responses[assistant_counter]})
                assistant_counter += 1
            else:
                result.append(msg)
        return result

    async def _is_diverged(
        self,
        *,
        pair_id: str,
        production_content: str,
        candidate_content: str,
        model: str,
        session_id: str,
    ) -> bool:
        if self._bertscore_scorer is None:
            from prompt_shadow.comparison.scorers.bertscore import BERTScoreScorer
            self._bertscore_scorer = BERTScoreScorer()

        dto = ShadowPairDTO(
            pair_id=pair_id,
            production_content=production_content,
            candidate_content=candidate_content,
            user_query="",
            model=model,
            candidate_prompt_hash=self._candidate_hash,
            session_id=session_id,
        )
        try:
            score_result = await self._bertscore_scorer.score(dto)
            f1: float = score_result.metadata.get("f1", score_result.score)
            return f1 < self._threshold
        except Exception as exc:
            logger.warning("replay: BERTScore failed pair_id=%s: %s", pair_id, exc)
            return False
