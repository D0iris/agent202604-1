"""Structured reasoning generation from utterance-alignment records."""

from __future__ import annotations

from typing import Any

from embodied_data_demo.dataset.schemas import build_reasoning_record
from embodied_data_demo.dataset.writers import JSONLWriter
from embodied_data_demo.language.utterance_types import Utterance
from embodied_data_demo.reasoning.llm_adapter import DeepSeekLLMAdapter
from embodied_data_demo.reasoning.normalizer import ReasoningNormalizer
from embodied_data_demo.reasoning.prompt_builder import ReasoningPromptBuilder


class ReasoningBuilder:
    """Generate one reasoning record per utterance-alignment record."""

    def __init__(
        self,
        *,
        writer: JSONLWriter | None,
        prompt_builder: ReasoningPromptBuilder,
        llm_adapter: DeepSeekLLMAdapter,
        normalizer: ReasoningNormalizer,
    ) -> None:
        self.writer = writer
        self.prompt_builder = prompt_builder
        self.llm_adapter = llm_adapter
        self.normalizer = normalizer
        self._counter = 0
        self._processed_utterance_ids: set[str] = set()
        self._records: list[dict[str, Any]] = []

    def build_from_alignments(
        self,
        *,
        session_id: str,
        utterances: list[Utterance],
        utterance_alignments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build reasoning records from utterances plus saved alignment context."""

        utterances_by_id = {utterance.utterance_id: utterance for utterance in utterances}
        records: list[dict[str, Any]] = []
        for alignment_record in utterance_alignments:
            utterance_id = str(alignment_record.get("utterance_id", ""))
            if utterance_id in self._processed_utterance_ids:
                continue
            utterance = utterances_by_id.get(utterance_id)
            if utterance is None:
                continue

            prompt = self.prompt_builder.build(utterance, alignment_record)
            llm_output = self.llm_adapter.generate(
                prompt,
                {
                    "utterance_text": utterance.asr_text or utterance.raw_text,
                    "target_object": (
                        alignment_record.get("target_object_candidates", [{}])[0]
                        if alignment_record.get("target_object_candidates")
                        else {}
                    ),
                    "linked_action_ids": list(alignment_record.get("linked_action_ids", [])),
                    "linked_event_ids": list(alignment_record.get("linked_event_ids", [])),
                    "context_summary": dict(alignment_record.get("context_summary", {})),
                },
            )
            self._counter += 1
            normalized = self.normalizer.normalize(
                reasoning_id=f"reasoning_{self._counter:05d}",
                session_id=session_id,
                utterance=utterance,
                alignment_record=alignment_record,
                llm_output=llm_output,
                llm_metadata={
                    "reasoning_mode": self.llm_adapter.config.mode,
                    "llm_provider": self.llm_adapter.config.provider,
                    "llm_model": self.llm_adapter.config.model,
                },
            )
            record = build_reasoning_record(normalized)
            self._processed_utterance_ids.add(utterance_id)
            self._records.append(record)
            records.append(record)
            if self.writer is not None:
                self.writer.write_record(record)

        return records

    def records(self) -> list[dict[str, Any]]:
        """Return all emitted reasoning records."""

        return list(self._records)
