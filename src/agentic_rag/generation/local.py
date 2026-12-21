"""Local Flan-T5 generator used when no Anthropic key is available.

Flan-T5-base is small enough to run on CPU. It is weaker at following a
citation format than Claude, which is why citations are requested in a second
call and then checked. The service does not invent citations the model omitted.
"""

from __future__ import annotations

from agentic_rag.generation.parse import parse_cited_ids, parse_model_text
from agentic_rag.generation.prompt import local_answer_prompt, local_cite_prompt
from agentic_rag.generation.schema import ABSTAIN_TEXT, AnswerDraft, RetrievedChunk

FLAN_MODEL_NAME = "google/flan-t5-base"


class FlanGenerator:
    """Two-call local generator: answer span, then cited chunk ids."""

    def __init__(self, model_name: str = FLAN_MODEL_NAME) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self._model.eval()

    @property
    def name(self) -> str:
        return self.model_name

    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.inference_mode():
            output = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self._tokenizer.decode(output[0], skip_special_tokens=True).strip()

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[AnswerDraft, str, int, int]:
        retrieved_ids = [chunk.chunk_id for chunk in chunks]
        answer_text = self._generate(local_answer_prompt(question, chunks), max_new_tokens=48)
        draft = parse_model_text(answer_text, retrieved_ids)
        if draft.abstain or draft.answer.strip().lower() == ABSTAIN_TEXT:
            raw = answer_text
            return AnswerDraft(answer=ABSTAIN_TEXT, cited_chunk_ids=[], abstain=True), raw, 0, 0

        cite_text = self._generate(
            local_cite_prompt(question, draft.answer, chunks), max_new_tokens=48
        )
        cited = parse_cited_ids(cite_text, retrieved_ids)
        raw = f"ANSWER: {draft.answer}\nCITES: {cite_text}"
        return (
            AnswerDraft(answer=draft.answer, cited_chunk_ids=cited, abstain=False),
            raw,
            0,
            0,
        )
