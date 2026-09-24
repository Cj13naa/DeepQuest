from __future__ import annotations

import base64
import logging
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, TypeVar

import pymupdf
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, ValidationError

from .clients.llm import supports_temperature
from .config import AppConfig, ModelProfile
from .retry import retry_forever

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)
_STRUCTURED_RETRY_LIMIT = 2


@dataclass(frozen=True)
class PdfTrimResult:
    data: bytes
    original_pages: int
    retained_pages: int
    reference_page: int | None = None


class PdfReaderService:
    """Structured PDF reader copied from the previous AD domain builder."""

    def __init__(self, client: AsyncOpenAI, profile: ModelProfile, config: AppConfig) -> None:
        self._client = client
        self._profile = profile
        self._config = config
        self._input_mode = config.pdf_reader.input_mode
        self._retry = config.retry

    async def extract(self, pdf_path: Path, prompt: str, schema: type[T]) -> T:
        logger.info("Reading: file=%s", pdf_path.resolve())
        original_data = pdf_path.read_bytes()
        try:
            trimmed = self._trim_references(original_data)
        except Exception:
            logger.exception(
                "PDF reference trim failed; using original file: %s",
                pdf_path.resolve(),
            )
            trimmed = PdfTrimResult(original_data, 0, 0)
        if trimmed.reference_page is None:
            logger.info(
                "PDF reference trim skipped: file=%s pages=%s reason=heading_not_found",
                pdf_path.resolve(),
                trimmed.original_pages or "unknown",
            )
        else:
            logger.info(
                "PDF references trimmed: file=%s reference_page=%s "
                "original_pages=%s retained_pages=%s original_bytes=%s trimmed_bytes=%s",
                pdf_path.resolve(),
                trimmed.reference_page,
                trimmed.original_pages,
                trimmed.retained_pages,
                len(original_data),
                len(trimmed.data),
            )
        file_input = await self._prepare_file_input(pdf_path, trimmed.data)
        try:
            result, response = await self._extract_pdf(
                pdf_path,
                prompt,
                file_input,
                schema,
            )
        except BadRequestError:
            if self._input_mode != "auto":
                raise
            result, response = await self._extract_pdf(
                pdf_path,
                prompt,
                await self._upload_pdf(pdf_path, trimmed.data),
                schema,
            )
        usage = getattr(response, "usage", None)
        input_details = getattr(usage, "input_tokens_details", None)
        logger.info(
            "Read finish: file=%s input_tokens=%s cached_input_tokens=%s output_tokens=%s",
            pdf_path.resolve(),
            getattr(usage, "input_tokens", "unknown"),
            getattr(input_details, "cached_tokens", "unknown"),
            getattr(usage, "output_tokens", "unknown"),
        )
        return result

    @staticmethod
    def _trim_references(pdf_data: bytes) -> PdfTrimResult:
        headings = {"references", "bibliography", "literature cited"}
        with pymupdf.open(stream=pdf_data, filetype="pdf") as document:
            original_pages = document.page_count
            for page_index in range(original_pages):
                page = document[page_index]
                for block in page.get_text("dict").get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        text = "".join(
                            span.get("text", "")
                            for span in line.get("spans", [])
                        )
                        normalized = re.sub(r"\s+", " ", text).strip(
                            " .:",
                        ).lower()
                        if normalized not in headings:
                            continue
                        reference_y = float(line["bbox"][1])
                        keep_reference_page = reference_y > page.rect.y0 + 72
                        retained_pages = page_index + int(keep_reference_page)
                        if keep_reference_page:
                            clip = pymupdf.Rect(
                                page.rect.x0,
                                page.rect.y0,
                                page.rect.x1,
                                reference_y,
                            )
                            page.clip_to_rect(clip)
                            page.set_cropbox(clip)
                        document.select(range(retained_pages))
                        return PdfTrimResult(
                            document.tobytes(
                                garbage=4,
                                deflate=True,
                                no_new_id=True,
                                reproducible=True,
                            ),
                            original_pages,
                            retained_pages,
                            page_index + 1,
                        )
            return PdfTrimResult(pdf_data, original_pages, original_pages)

    async def _prepare_file_input(
        self,
        pdf_path: Path,
        pdf_data: bytes,
    ) -> dict[str, str]:
        if self._input_mode == "upload":
            return await self._upload_pdf(pdf_path, pdf_data)
        encoded = base64.b64encode(pdf_data).decode("ascii")
        return {"type": "input_file", "filename": pdf_path.name,
                "file_data": f"data:application/pdf;base64,{encoded}"}

    async def _upload_pdf(
        self,
        pdf_path: Path,
        pdf_data: bytes,
    ) -> dict[str, str]:
        async def upload() -> Any:
            with BytesIO(pdf_data) as stream:
                stream.name = pdf_path.name
                return await self._client.files.create(
                    file=stream, purpose="user_data", extra_body={"model": self._profile.model},
                )
        result = await retry_forever(
            upload, operation_name=f"upload PDF {pdf_path.name}",
            initial_delay_seconds=self._retry.initial_delay_seconds,
            max_delay_seconds=self._retry.max_delay_seconds,
        )
        return {"type": "input_file", "file_id": result.id}

    async def _extract_pdf(self, pdf_path: Path, prompt: str, file_input: dict[str, str],
                           schema: type[T]) -> tuple[T, Any]:
        kwargs: dict[str, Any] = {
            "model": self._profile.model, "max_output_tokens": self._profile.max_output_tokens,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": prompt}],
                },
                {
                    "role": "user",
                    "content": [file_input],
                },
            ],
            "text_format": schema,
        }
        if (
            self._profile.temperature is not None
            and supports_temperature(self._config, self._profile)
        ):
            kwargs["temperature"] = self._profile.temperature
        if self._profile.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self._profile.reasoning_effort}
        for retry_index in range(_STRUCTURED_RETRY_LIMIT + 1):
            try:
                response = await retry_forever(
                    lambda: self._client.responses.parse(**kwargs),
                    operation_name=f"extract PDF {pdf_path.name}",
                    initial_delay_seconds=self._retry.initial_delay_seconds,
                    max_delay_seconds=self._retry.max_delay_seconds,
                )
            except ValidationError as exc:
                if retry_index >= _STRUCTURED_RETRY_LIMIT:
                    raise
                logger.warning(
                    "Invalid structured PDF response; retrying: file=%s retry=%s/%s error=%s",
                    pdf_path.resolve(),
                    retry_index + 1,
                    _STRUCTURED_RETRY_LIMIT,
                    exc,
                )
                continue
            if response.output_parsed is None:
                raise ValueError(
                    f"PDF reader returned no parsed {schema.__name__}: {pdf_path.name}",
                )
            return response.output_parsed, response
        raise RuntimeError("Structured PDF extraction retry loop ended unexpectedly")
