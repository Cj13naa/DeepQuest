from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from .config import Specter2Config


class Specter2Encoder:
    """Encode Finding Cards and queries with local SPECTER2 weights."""

    def __init__(self, config: Specter2Config) -> None:
        for name in ("base_model", "paper_adapter", "query_adapter"):
            path = getattr(config, name)
            if not path.is_dir():
                raise FileNotFoundError(f"SPECTER2 {name} directory not found: {path}")
        try:
            import torch
            from adapters import AutoAdapterModel
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "SPECTER2 requires torch, transformers and adapters",
            ) from exc

        adapter_logger = logging.getLogger("adapters.model_mixin")
        previous_level = adapter_logger.level
        adapter_logger.setLevel(logging.ERROR)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(config.base_model),
                local_files_only=True,
            )
            self._model = AutoAdapterModel.from_pretrained(
                str(config.base_model),
                local_files_only=True,
            )
            self._paper_adapter = self._model.load_adapter(
                str(config.paper_adapter),
                load_as="proximity",
                set_active=True,
            )
            self._query_adapter = self._model.load_adapter(
                str(config.query_adapter),
                load_as="adhoc_query",
                set_active=False,
            )
        finally:
            adapter_logger.setLevel(previous_level)
        self._torch = torch
        self._config = config
        self._device = (
            config.device
            if config.device != "auto"
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model.to(self._device)
        self._model.eval()

    def encode_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("query cannot be empty")
        return self._encode([query], self._query_adapter)[0]

    def encode_findings(
        self,
        findings: Sequence[tuple[str, str]],
    ) -> np.ndarray:
        if not findings:
            return np.empty(
                (0, int(self._model.config.hidden_size)),
                dtype=np.float32,
            )
        separator = self._tokenizer.sep_token or "[SEP]"
        texts = [f"{finding}{separator}{evidence}" for finding, evidence in findings]
        return self._encode(texts, self._paper_adapter)

    def _encode(self, texts: list[str], adapter_name: str) -> np.ndarray:
        self._model.set_active_adapters(adapter_name)
        batches: list[np.ndarray] = []
        with self._torch.no_grad():
            for start in range(0, len(texts), self._config.batch_size):
                tokens = self._tokenizer(
                    texts[start : start + self._config.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self._config.max_tokens,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                tokens = {
                    name: value.to(self._device)
                    for name, value in tokens.items()
                }
                embeddings = self._model(**tokens).last_hidden_state[:, 0, :]
                embeddings = self._torch.nn.functional.normalize(
                    embeddings,
                    p=2,
                    dim=1,
                )
                batches.append(embeddings.cpu().numpy().astype(np.float32))
        return np.concatenate(batches, axis=0)
