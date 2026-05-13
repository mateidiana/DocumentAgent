"""
Unit Tests for the Evaluation System

Run with: pytest tests/test_evaluation.py
"""

import pytest
import json
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock


# Mock the dependencies that require external services
class MockEvaluationMetrics:
    """Mock evaluation metrics for testing"""
    def __init__(self):
        self.queries = []
        self.retrievals = []
        self.answers = []
        self.tool_calls = []

    def log_query(self, query: str, chat_history: str = ""):
        """Log a query"""
        self.queries.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "history_length": len(chat_history),
        })

    def log_retrieval(self, query: str, results: list, relevance_scores: list = None):
        """Log retrieval metrics"""
        self.retrievals.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "num_results": len(results),
            "avg_score": sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0,
        })

    def log_tool_call(self, tool_name: str, tool_input: str, observation: str, iteration: int):
        """Log tool calls"""
        self.tool_calls.append({
            "timestamp": datetime.now().isoformat(),
            "tool": tool_name,
            "input": tool_input[:100],
            "observation_length": len(observation),
            "iteration": iteration,
        })

    def log_answer(self, query: str, answer: str, tool_used: str, iterations: int):
        """Log final answer with metrics"""
        answer_quality = self._evaluate_answer_quality(answer)
        self.answers.append({
            "timestamp": datetime.now().isoformat(),
            "query": query[:100],
            "answer_length": len(answer),
            "quality_score": answer_quality,
            "tool_used": tool_used,
            "iterations": iterations,
        })

    def _evaluate_answer_quality(self, answer: str) -> float:
        """Simple heuristic to estimate answer quality (0-1 scale)"""
        score = 0.5

        if len(answer) < 20:
            score -= 0.3
        elif len(answer) > 100:
            score += 0.2

        uncertainty_words = ["unclear", "uncertain", "not sure", "don't know", "cannot find"]
        if any(word in answer.lower() for word in uncertainty_words):
            score -= 0.2

        if any(phrase in answer.lower() for phrase in ["page", "chapter", "section", "specifically"]):
            score += 0.1

        return max(0.0, min(1.0, score))

    def get_summary(self) -> dict:
        """Get overall evaluation summary"""
        total_queries = len(self.queries)
        total_tools = len(self.tool_calls)
        total_answers = len(self.answers)

        avg_iterations = (sum(a["iterations"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_quality = (sum(a["quality_score"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_retrieval_score = (sum(r["avg_score"] for r in self.retrievals) / len(self.retrievals)) if self.retrievals else 0

        return {
            "total_queries": total_queries,
            "total_tool_calls": total_tools,
            "total_answers": total_answers,
            "avg_iterations": round(avg_iterations, 2),
            "avg_answer_quality": round(avg_quality, 3),
            "avg_retrieval_score": round(avg_retrieval_score, 3),
            "queries": self.queries[-10:],
            "tool_calls": self.tool_calls[-10:],
            "answers": self.answers[-10:],
        }

    def reset(self):
        """Reset all metrics"""
        self.queries.clear()
        self.retrievals.clear()
        self.answers.clear()
        self.tool_calls.clear()


class TestEvaluationMetrics:
    """Test the evaluation metrics system"""

    @pytest.fixture
    def metrics(self):
        """Create a metrics instance"""
        return MockEvaluationMetrics()

    def test_log_query(self, metrics):
        """Test query logging"""
        metrics.log_query("What is AI?", "Previous context")
        assert len(metrics.queries) == 1
        assert metrics.queries[0]["query"] == "What is AI?"
        assert metrics.queries[0]["history_length"] == 16

    def test_log_tool_call(self, metrics):
        """Test tool call logging"""
        metrics.log_tool_call("search_document", "AI", "Found results...", 0)
        assert len(metrics.tool_calls) == 1
        assert metrics.tool_calls[0]["tool"] == "search_document"
        assert metrics.tool_calls[0]["iteration"] == 0

    def test_answer_quality_excellent(self, metrics):
        """Test quality scoring for good answers"""
        good_answer = "Based on page 5, machine learning is a subset of artificial intelligence that focuses on learning from data. Specifically, it uses algorithms to identify patterns and make predictions."
        score = metrics._evaluate_answer_quality(good_answer)
        assert score > 0.6  # Should be good quality

    def test_answer_quality_poor(self, metrics):
        """Test quality scoring for poor answers"""
        poor_answer = "I don't know"
        score = metrics._evaluate_answer_quality(poor_answer)
        assert score < 0.5  # Should be poor quality

    def test_answer_quality_uncertain(self, metrics):
        """Test quality scoring for uncertain answers"""
        uncertain_answer = "I'm not sure, but it might be something about artificial intelligence, though I cannot find exact details."
        score = metrics._evaluate_answer_quality(uncertain_answer)
        assert score < 0.5  # Should have penalty for uncertainty

    def test_log_answer(self, metrics):
        """Test answer logging"""
        metrics.log_answer("What is AI?", "AI is artificial intelligence", "search_document", 2)
        assert len(metrics.answers) == 1
        assert metrics.answers[0]["tool_used"] == "search_document"
        assert metrics.answers[0]["iterations"] == 2

    def test_get_summary(self, metrics):
        """Test summary generation"""
        # Add some data
        metrics.log_query("Q1")
        metrics.log_query("Q2")
        metrics.log_tool_call("search_document", "input", "output", 0)
        metrics.log_answer("Q1", "Answer 1", "search_document", 1)
        metrics.log_answer("Q2", "Answer 2", "summarize_document", 2)

        summary = metrics.get_summary()
        assert summary["total_queries"] == 2
        assert summary["total_answers"] == 2
        assert summary["total_tool_calls"] == 1
        assert summary["avg_iterations"] == 1.5

    def test_reset_metrics(self, metrics):
        """Test resetting metrics"""
        metrics.log_query("Q1")
        metrics.log_answer("Q1", "A1", "search_document", 1)
        assert len(metrics.queries) == 1

        metrics.reset()
        assert len(metrics.queries) == 0
        assert len(metrics.answers) == 0
        assert len(metrics.tool_calls) == 0

    def test_quality_score_bounds(self, metrics):
        """Test that quality scores are always between 0 and 1"""
        test_answers = [
            "x",  # Very short
            "a" * 200,  # Very long
            "I don't know anything",  # Uncertain
            "Specifically on page 3, the answer is detailed and comprehensive.",  # Good
        ]

        for answer in test_answers:
            score = metrics._evaluate_answer_quality(answer)
            assert 0.0 <= score <= 1.0, f"Score {score} out of bounds for answer: {answer}"

    def test_multiple_queries_averaging(self, metrics):
        """Test that multiple queries are averaged correctly"""
        queries_data = [
            ("Q1", "Answer with high quality and specific details on page 5", 1),
            ("Q2", "I'm not sure", 2),
            ("Q3", "This is a moderate answer with some details", 3),
        ]

        for query, answer, iterations in queries_data:
            metrics.log_query(query)
            metrics.log_answer(query, answer, "search_document", iterations)

        summary = metrics.get_summary()
        assert summary["total_answers"] == 3
        assert summary["avg_iterations"] == 2.0  # (1+2+3)/3
        assert 0.3 < summary["avg_answer_quality"] < 0.8  # Should be in reasonable range


class TestQualityScoringEdgeCases:
    """Test edge cases for quality scoring"""

    @pytest.fixture
    def metrics(self):
        return MockEvaluationMetrics()

    def test_empty_answer(self, metrics):
        """Test scoring for empty answer"""
        score = metrics._evaluate_answer_quality("")
        assert 0.0 <= score <= 1.0

    def test_very_long_answer(self, metrics):
        """Test scoring for very long answer"""
        long_answer = "x" * 1000
        score = metrics._evaluate_answer_quality(long_answer)
        assert score > 0.5  # Should get bonus for length

    def test_answer_with_specific_keywords(self, metrics):
        """Test scoring boost for specific keywords"""
        answer_without_keywords = "The answer is something relevant."
        answer_with_keywords = "On page 5, specifically in chapter 2, section 3, the answer is relevant."

        score1 = metrics._evaluate_answer_quality(answer_without_keywords)
        score2 = metrics._evaluate_answer_quality(answer_with_keywords)

        assert score2 >= score1  # Should have boost for keywords


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
