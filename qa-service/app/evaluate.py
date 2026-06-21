"""LLM-as-judge evaluation (Part 2).

For each test case we run the real query pipeline to produce a generated answer,
then ask an LLM judge to score that answer against the expected answer on a
0..1 scale with a short justification. No external eval framework is used — just
a dedicated generator in JSON mode.
"""

from __future__ import annotations

import json
from typing import List

from .components import build_generator
from .config import Settings
from .rag import RAGService
from .schemas import EvaluateResponse, EvaluationResult, TestCase

JUDGE_PROMPT = """You are a strict evaluator of a question-answering system.

Compare the GENERATED ANSWER against the EXPECTED ANSWER for the given QUESTION.
Score how well the generated answer matches the expected answer in factual
correctness and completeness.

Scoring guidance (a float from 0.0 to 1.0):
- 1.0 = fully correct and complete, matches the expected answer
- 0.5 = partially correct or missing important detail
- 0.0 = incorrect, contradictory, or no relevant answer

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

GENERATED ANSWER:
{generated_answer}

Respond with ONLY a JSON object of the form:
{{"score": <float between 0 and 1>, "reasoning": "<one short sentence>"}}"""


class Evaluator:
    def __init__(self, settings: Settings, rag_service: RAGService):
        self.rag_service = rag_service
        # Dedicated generator in JSON mode for deterministic, parseable scoring.
        self.judge = build_generator(settings, json_mode=True)

    def evaluate(self, test_cases: List[TestCase]) -> EvaluateResponse:
        results: List[EvaluationResult] = []
        for case in test_cases:
            generated_answer, _ = self.rag_service.query(case.question)
            score, reasoning = self._judge(
                question=case.question,
                expected_answer=case.expected_answer,
                generated_answer=generated_answer,
            )
            results.append(
                EvaluationResult(
                    question=case.question,
                    generated_answer=generated_answer,
                    score=score,
                    reasoning=reasoning,
                )
            )

        total = len(results)
        avg_score = round(sum(r.score for r in results) / total, 4) if total else 0.0
        return EvaluateResponse(total=total, avg_score=avg_score, results=results)

    def _judge(self, *, question: str, expected_answer: str, generated_answer: str):
        prompt = JUDGE_PROMPT.format(
            question=question,
            expected_answer=expected_answer,
            generated_answer=generated_answer,
        )
        replies = self.judge.run(prompt=prompt).get("replies", [])
        raw = replies[0] if replies else ""
        return self._parse(raw)

    @staticmethod
    def _parse(raw: str):
        """Parse the judge's JSON, clamping score to [0, 1] and degrading gracefully."""
        try:
            data = json.loads(raw)
            score = float(data.get("score", 0.0))
            score = max(0.0, min(1.0, score))
            reasoning = str(data.get("reasoning", "")).strip() or "No reasoning provided."
            return score, reasoning
        except (json.JSONDecodeError, TypeError, ValueError):
            return 0.0, f"Could not parse judge response: {raw[:200]}"
