from __future__ import annotations

from typing import Any
import requests

from src.config import Settings, get_settings


class SIEConfigurationError(RuntimeError):
    """Raised when SIE credentials or cookbook endpoint details are missing."""


class SIEClient:
    """Thin wrapper around the Superlinked Inference Engine (SIE Serverless) API.

    IMPORTANT: Per project rules, no SIE endpoints or payload shapes are guessed.
    Before running `extract` or `retrieve --mode sie`, check the Superlinked SIE
    cookbook and fill in the three TODO sections below:
      1. Exact HTTP endpoint paths relative to `SIE_BASE_URL`
      2. Authentication header format (e.g. Authorization: Bearer <key> vs x-api-key)
      3. Request JSON schema & response JSON field paths
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.sie_base_url.rstrip("/")
        self.api_key = self.settings.sie_api_key
        self.session = requests.Session()

    def _validate_credentials(self) -> None:
        if not self.base_url or not self.api_key or self.api_key == "MY_SIE_API_KEY":
            raise SIEConfigurationError(
                "SIE_BASE_URL and SIE_API_KEY must be set in .env before calling SIE."
            )

    def _headers(self) -> dict[str, str]:
        # TODO(SIE-cookbook): Confirm the exact auth header required by SIE Serverless
        # (e.g., {"Authorization": f"Bearer {self.api_key}"} or {"x-api-key": self.api_key}).
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def extract_structured(self, text: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Extract typed postmortem fields from an issue using SIE structured extraction."""
        self._validate_credentials()
        # TODO(SIE-cookbook): Check the SIE cookbook for structured extraction:
        #   - Endpoint path (e.g., f"{self.base_url}/v1/extract/<model>")
        #   - Request payload keys (text/document, JSON schema field name, model name)
        #   - Response parsing to return a dict matching `EXTRACTION_JSON_SCHEMA`
        #
        # Example skeleton once verified against the SIE cookbook:
        # resp = self.session.post(
        #     f"{self.base_url}<COOKBOOK_EXTRACT_PATH>",
        #     headers=self._headers(),
        #     json={"text": text, "schema": schema},
        #     timeout=60,
        # )
        # resp.raise_for_status()
        # return resp.json()["<COOKBOOK_RESULT_FIELD>"]
        raise NotImplementedError(
            "TODO(SIE-cookbook): Implement SIEClient.extract_structured using the exact "
            "endpoint and payload from the Superlinked SIE cookbook."
        )

    def encode_texts(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Encode code chunks or search queries into embedding vectors using SIE."""
        self._validate_credentials()
        # TODO(SIE-cookbook): Check the SIE cookbook for embeddings / encode:
        #   - Endpoint path (e.g., f"{self.base_url}/v1/encode/<model>")
        #   - Request payload keys (inputs/texts list, model parameter if needed)
        #   - Response parsing to return list[list[float]] aligned with `texts`
        #
        # Example skeleton once verified against the SIE cookbook:
        # resp = self.session.post(
        #     f"{self.base_url}<COOKBOOK_ENCODE_PATH>",
        #     headers=self._headers(),
        #     json={"inputs": texts},
        #     timeout=60,
        # )
        # resp.raise_for_status()
        # return resp.json()["<COOKBOOK_EMBEDDINGS_FIELD>"]
        raise NotImplementedError(
            "TODO(SIE-cookbook): Implement SIEClient.encode_texts using the exact "
            "endpoint and payload from the Superlinked SIE cookbook."
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rerank candidate code chunks against the extracted postmortem query using SIE.

        Expected return shape: list of {"index": int, "score": float} sorted descending.
        """
        self._validate_credentials()
        # TODO(SIE-cookbook): Check the SIE cookbook for reranking / scoring:
        #   - Endpoint path (e.g., f"{self.base_url}/v1/rerank" or "/v1/score/<model>")
        #   - Request payload keys (query, documents/texts, top_k/top_n)
        #   - Response parsing to return [{"index": int, "score": float}, ...]
        #
        # Example skeleton once verified against the SIE cookbook:
        # resp = self.session.post(
        #     f"{self.base_url}<COOKBOOK_RERANK_PATH>",
        #     headers=self._headers(),
        #     json={"query": query, "documents": documents, "top_k": top_k},
        #     timeout=60,
        # )
        # resp.raise_for_status()
        # return resp.json()["<COOKBOOK_RESULTS_FIELD>"]
        raise NotImplementedError(
            "TODO(SIE-cookbook): Implement SIEClient.rerank using the exact "
            "endpoint and payload from the Superlinked SIE cookbook."
        )
