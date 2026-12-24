import os
import unittest
from contextlib import nullcontext
from unittest.mock import Mock
from unittest.mock import patch

from app.documents import SourceBlock
from app.retrieval import _cached_vectors, embedding_configured, search
from app.workflow import index_sources


class RetrievalModeTests(unittest.TestCase):
    def setUp(self):
        self.lines = index_sources([
            SourceBlock(text="用 Python 实现服务接口"),
            SourceBlock(text="熟悉 Python 基础语法"),
        ])

    def test_embedding_and_rrf_return_source_linked_results_and_usage(self):
        query = "设计 Python 服务接口"
        vectors = {
            query: [1.0, 0.0],
            "用 Python 实现服务接口": [0.99, 0.01],
            "熟悉 Python 基础语法": [0.0, 1.0],
        }
        with patch.dict(os.environ, {
            "RECRUIT_EMBEDDING_MODEL": "test-embedding",
            "RECRUIT_EMBEDDING_BASE_URL": "https://embedding.example/v1",
            "RECRUIT_EMBEDDING_API_KEY": "test-key",
        }), \
             patch("app.retrieval._cached_vectors", return_value=(vectors, [], 12)):
            embedding, strategy, tokens = search(query, self.lines, top_k=2, strategy="embedding")
            fused, fused_strategy, fused_tokens = search(query, self.lines, top_k=2, strategy="rrf")
        self.assertEqual(strategy, "embedding")
        self.assertEqual(embedding[0].citation_id, "CV-001")
        self.assertEqual(tokens, 12)
        self.assertEqual(fused_strategy, "rrf")
        self.assertEqual(fused[0].citation_id, "CV-001")
        self.assertEqual(fused_tokens, 12)

    def test_embedding_request_uses_its_own_endpoint_and_key(self):
        database = Mock()
        database.execute.return_value.fetchall.return_value = []
        response = Mock()
        response.json.return_value = {
            "data": [{"index": 0, "embedding": [0.1, 0.2]}],
            "usage": {"total_tokens": 3},
        }
        with patch.dict(os.environ, {
            "RECRUIT_EMBEDDING_BASE_URL": "https://embedding.example/v1/",
            "RECRUIT_EMBEDDING_API_KEY": "embedding-test-key",
        }), patch("app.storage.connection", return_value=nullcontext(database)), \
             patch("app.retrieval.httpx.post", return_value=response) as post:
            vectors, _, tokens = _cached_vectors("test-embedding", ["Python service"])

        self.assertEqual(vectors["Python service"], [0.1, 0.2])
        self.assertEqual(tokens, 3)
        self.assertEqual(post.call_args.args[0], "https://embedding.example/v1/embeddings")
        self.assertEqual(post.call_args.kwargs["headers"], {
            "Authorization": "Bearer embedding-test-key",
        })

    def test_embedding_requires_its_own_api_key(self):
        with patch.dict(os.environ, {
            "RECRUIT_EMBEDDING_MODEL": "test-embedding",
            "RECRUIT_EMBEDDING_BASE_URL": "https://embedding.example/v1",
        }, clear=True):
            self.assertFalse(embedding_configured())
            os.environ["RECRUIT_EMBEDDING_API_KEY"] = "test-key"
            self.assertTrue(embedding_configured())

    def test_embedding_modes_fall_back_to_bm25_without_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            hits, strategy, tokens = search(
                "Python 服务接口", self.lines, top_k=2, strategy="embedding",
            )
        self.assertEqual(strategy, "bm25")
        self.assertTrue(hits)
        self.assertIsNone(tokens)
