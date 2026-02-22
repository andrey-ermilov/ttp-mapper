import json
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder


class MitreSearch:

    def __init__(
        self,
        data_dir: str,
        embd_model_path: str,
        top_k: int,
        top_n: int,
        index_file: str,
        rerank_model_path: Optional[str] = None,
        use_rerank: bool = False,
    ):
        self.data_dir = data_dir
        self.embd_model_path = embd_model_path
        self.index_file = index_file

        self.top_k = top_k
        self.top_n = top_n
        self.use_rerank = use_rerank

        self.techniques = self._load_techniques()

        self.index = self._ensure_faiss_index()

        self.emb_model = SentenceTransformer(self.embd_model_path)

        self.reranker = None
        if self.use_rerank and rerank_model_path:
            self.reranker = CrossEncoder(rerank_model_path)

    def _load_techniques(self) -> List[Dict]:
        data_path = Path(self.data_dir)
        techniques = []

        for file_path in data_path.glob('*.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                techniques.append(json.load(f))

        if not techniques:
            raise ValueError(f'No techniques found in {self.data_dir}')

        return techniques


    def _index_exists(self) -> bool:
        path = Path(self.index_file)
        return path.exists() and path.is_file()


    def _build_embeddings(self) -> np.ndarray:
        model = SentenceTransformer(self.embd_model_path)
        texts = [t['embedding_text'] for t in self.techniques]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return np.array(embeddings, dtype=np.float32)


    def _build_hnsw_index(
        self,
        embeddings: np.ndarray,
        m_parameter: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64
    ) -> faiss.IndexHNSWFlat:

        dimension = embeddings.shape[1]
        index = faiss.IndexHNSWFlat(dimension, m_parameter)

        index.hnsw.efConstruction = ef_construction
        index.add(embeddings)
        index.hnsw.efSearch = ef_search

        return index


    def _ensure_faiss_index(self) -> faiss.IndexHNSWFlat:

        if self._index_exists():
            print('FAISS index found. Loading...')
            return faiss.read_index(self.index_file)

        print('FAISS index not found. Building new index...')

        embeddings = self._build_embeddings()
        index = self._build_hnsw_index(embeddings)

        Path(self.index_file).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, self.index_file)

        print(f'FAISS index saved to {self.index_file}')

        return index


    def search(self, query: str) -> List[Dict]:

        query_embedding = self.emb_model.encode(
            [query],
            normalize_embeddings=True
        )
        query_embedding = np.array(query_embedding, dtype=np.float32)

        scores, indices = self.index.search(query_embedding, self.top_k)

        top_candidates = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            technique = self.techniques[idx]

            top_candidates.append({
                'score': float(score),
                'embedding_text': technique['embedding_text'],
                'id': technique.get('id'),
                'name': technique.get('name'),
            })

        if self.use_rerank and self.reranker is not None:

            pairs = [(query, cand['embedding_text']) for cand in top_candidates]
            rerank_scores = self.reranker.predict(pairs)

            for cand, rscore in zip(top_candidates, rerank_scores):
                cand['score'] = float(rscore)

            top_candidates = sorted(
                top_candidates,
                key=lambda x: x['score'],
                reverse=True
            )

        return top_candidates[:self.top_n]