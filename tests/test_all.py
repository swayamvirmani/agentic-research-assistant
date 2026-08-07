"""
Test suite for RAG pipeline, agents, and API.

Run: pytest tests/ -v --cov=. --cov-report=html
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch, AsyncMock


# ── RAG Tests ─────────────────────────────────────────────────────────────────


class TestDocumentChunker:
    def setup_method(self):
        from rag.chunker import DocumentChunker, ChunkStrategy
        self.chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)

    def test_basic_chunking(self):
        text = "This is a test document. " * 50
        chunks = self.chunker.chunk_document(text, "test_doc_001")
        assert len(chunks) > 0
        assert all(c.chunk_id.startswith("test_doc_001") for c in chunks)

    def test_chunk_has_metadata(self):
        text = "Short document with metadata."
        chunks = self.chunker.chunk_document(text, "doc1", metadata={"source": "test"})
        assert chunks[0].metadata["source"] == "test"

    def test_chunk_overlap(self):
        chunker_with_overlap = __import__(
            "rag.chunker", fromlist=["DocumentChunker"]
        ).DocumentChunker(chunk_size=50, chunk_overlap=10)
        text = "word " * 100
        chunks = chunker_with_overlap.chunk_document(text, "doc1")
        # With overlap, adjacent chunks should share some content
        assert len(chunks) >= 2

    def test_empty_text(self):
        chunks = self.chunker.chunk_document("   ", "empty_doc")
        assert len(chunks) == 0

    def test_short_text_single_chunk(self):
        text = "This is a very short document."
        chunks = self.chunker.chunk_document(text, "short_doc")
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_token_count_within_limit(self):
        text = "Token counting test. " * 200
        chunks = self.chunker.chunk_document(text, "token_doc")
        for chunk in chunks:
            assert chunk.token_count <= 120  # chunk_size + small buffer


class TestHybridRetriever:
    def setup_method(self):
        # Mock embedder to avoid API calls in tests
        self.mock_embedder = MagicMock()
        import numpy as np
        self.mock_embedder.embed.return_value = np.random.rand(5, 384).astype("float32")
        self.mock_embedder.embed_one.return_value = np.random.rand(384).astype("float32")

    def _make_chunks(self, n: int = 5):
        from rag.chunker import Chunk
        return [
            Chunk(
                chunk_id=f"doc1_chunk_{i:04d}",
                doc_id="doc1",
                text=f"This is test chunk number {i} about machine learning and AI.",
                token_count=15,
                start_char=i * 100,
                end_char=(i + 1) * 100,
                metadata={"source": "test.pdf"},
            )
            for i in range(n)
        ]

    def test_add_chunks_and_search(self):
        from rag.retriever import HybridRetriever
        import numpy as np

        self.mock_embedder.embed.return_value = np.random.rand(5, 384).astype("float32")
        self.mock_embedder.embed_one.return_value = np.random.rand(384).astype("float32")

        retriever = HybridRetriever(embedder=self.mock_embedder, index_path="/tmp/test_index")
        chunks = self._make_chunks(5)
        retriever.add_chunks(chunks)

        assert retriever.chunk_count == 5

        results = retriever.search("machine learning", top_k=3)
        assert len(results) <= 3
        assert all(hasattr(r, "rrf_score") for r in results)

    def test_rrf_fusion_ordering(self):
        from rag.retriever import HybridRetriever
        import numpy as np

        retriever = HybridRetriever(embedder=self.mock_embedder, index_path="/tmp/test_index2")
        # Test that RRF scores are computed correctly
        dense = [(0, 0.9), (1, 0.8), (2, 0.7)]
        bm25 = [(2, 5.0), (0, 3.0), (1, 1.0)]

        results = retriever._rrf_fusion(dense, bm25, top_k=3)
        # Results should be sorted by RRF score
        scores = [r.rrf_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_retriever_returns_empty(self):
        from rag.retriever import HybridRetriever
        retriever = HybridRetriever(embedder=self.mock_embedder, index_path="/tmp/test_empty")
        results = retriever.search("test query")
        assert results == []


# ── Agent Tests ───────────────────────────────────────────────────────────────


class TestCalculatorTool:
    def setup_method(self):
        from agents.tools import CalculatorTool
        self.calc = CalculatorTool()

    def test_basic_arithmetic(self):
        result = self.calc("2 + 3 * 4")
        assert result.success
        assert result.output == "14"

    def test_math_functions(self):
        result = self.calc("sqrt(16)")
        assert result.success
        assert result.output == "4.0"

    def test_pi_constant(self):
        result = self.calc("round(pi, 4)")
        assert result.success
        assert result.output == "3.1416"

    def test_forbidden_operations(self):
        result = self.calc("__import__('os').system('ls')")
        assert not result.success

    def test_invalid_expression(self):
        result = self.calc("not_a_function(42)")
        assert not result.success


class TestPythonREPLTool:
    def setup_method(self):
        from agents.tools import PythonREPLTool
        self.repl = PythonREPLTool()

    def test_simple_computation(self):
        result = self.repl("x = 5 * 7\nprint(x)")
        assert result.success
        assert "35" in result.output

    def test_blocks_dangerous_imports(self):
        result = self.repl("import os\nos.system('ls')")
        assert not result.success
        assert "Blocked" in result.error

    def test_arithmetic_output(self):
        result = self.repl("2 ** 10")
        assert result.success
        assert "1024" in result.output


class TestCriticAgent:
    def setup_method(self):
        self.mock_llm = MagicMock()
        self.mock_llm.json_chat.return_value = {
            "scores": {
                "faithfulness": 0.9,
                "completeness": 0.85,
                "coherence": 0.95,
                "citation_quality": 0.8,
            },
            "overall": 0.88,
            "feedback": "Good answer, well-cited",
            "issues": [],
        }

    def test_weighted_score_computation(self):
        from agents.critic import CriticAgent
        critic = CriticAgent()
        scores = {
            "faithfulness": 1.0,
            "completeness": 1.0,
            "coherence": 1.0,
            "citation_quality": 1.0,
        }
        result = critic._compute_weighted_score(scores)
        assert result == 1.0

    def test_clamps_scores_to_range(self):
        from agents.critic import CriticAgent
        critic = CriticAgent()
        scores = {
            "faithfulness": 1.5,  # Out of range
            "completeness": -0.1,  # Out of range
            "coherence": 0.8,
            "citation_quality": 0.7,
        }
        result = critic._compute_weighted_score(scores)
        assert 0.0 <= result <= 1.0


# ── RAG Pipeline Integration Tests ───────────────────────────────────────────


class TestRAGPipeline:
    @pytest.fixture
    def pipeline_with_mocks(self, tmp_path):
        import numpy as np
        from unittest.mock import patch, MagicMock

        mock_embedder = MagicMock()
        mock_embedder.embed.return_value = np.random.rand(10, 384).astype("float32")
        mock_embedder.embed_one.return_value = np.random.rand(384).astype("float32")

        mock_reranker = MagicMock()
        mock_reranker.rerank.side_effect = lambda query, results, top_n: results[:top_n]

        with patch("rag.pipeline.get_embedder", return_value=mock_embedder), \
             patch("rag.pipeline.get_reranker", return_value=mock_reranker), \
             patch("rag.pipeline.settings") as mock_settings:

            mock_settings.faiss_index_path = str(tmp_path / "index")
            mock_settings.chunk_size = 512
            mock_settings.chunk_overlap = 64
            mock_settings.top_k_retrieval = 10
            mock_settings.top_k_rerank = 4
            mock_settings.hybrid_alpha = 0.5
            mock_settings.openai_embedding_model = "text-embedding-3-small"

            from rag.pipeline import RAGPipeline
            pipeline = RAGPipeline.__new__(RAGPipeline)
            from rag.chunker import DocumentChunker
            from rag.retriever import HybridRetriever

            pipeline.embedder = mock_embedder
            pipeline.chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
            pipeline.retriever = HybridRetriever(
                embedder=mock_embedder, index_path=str(tmp_path / "index")
            )
            pipeline.reranker = mock_reranker
            pipeline._doc_registry = {}

            yield pipeline

    def test_ingest_text(self, pipeline_with_mocks):
        result = pipeline_with_mocks.ingest_text(
            "The attention mechanism is a key innovation in deep learning. " * 20,
            doc_id="test_doc",
        )
        assert result["status"] == "indexed"
        assert result["chunks"] > 0
        assert pipeline_with_mocks.retriever.chunk_count > 0

    def test_build_context(self, pipeline_with_mocks):
        # Ingest first
        pipeline_with_mocks.ingest_text(
            "Transformers use self-attention to process sequences. " * 20,
            doc_id="test_doc2",
        )
        results = pipeline_with_mocks.retrieve("What is attention?", rerank=False)
        context, citations = pipeline_with_mocks.build_context(results)
        assert isinstance(context, str)
        assert isinstance(citations, list)


# ── API Tests ─────────────────────────────────────────────────────────────────


class TestAPIHealth:
    @pytest.mark.asyncio
    async def test_health_endpoint(self):
        from httpx import AsyncClient, ASGITransport
        from api.main import app

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "version" in data


# ── Utility Tests ─────────────────────────────────────────────────────────────


class TestReasoningTrace:
    def test_trace_creation(self):
        from utils.tracing import ReasoningTrace, AgentStep
        trace = ReasoningTrace(query="test query")
        assert trace.query == "test query"
        assert len(trace.steps) == 0

    def test_add_step(self):
        from utils.tracing import ReasoningTrace, AgentStep
        trace = ReasoningTrace(query="test")
        step = AgentStep(agent="TestAgent", action="test_action")
        step.latency_ms = 100.0
        trace.add_step(step)
        assert len(trace.steps) == 1

    def test_trace_serialization(self):
        from utils.tracing import ReasoningTrace, AgentStep
        trace = ReasoningTrace(query="test")
        step = AgentStep(agent="Router", action="classify")
        step.latency_ms = 50.0
        trace.add_step(step)
        trace.complete("Final answer")

        d = trace.to_dict()
        assert d["query"] == "test"
        assert d["final_answer"] == "Final answer"
        assert d["success"] is True
        assert len(d["steps"]) == 1
