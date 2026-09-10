"""Small, bounded clients for human-declared read-only knowledge tools."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import html
import json
import re
from typing import Any, Callable
from urllib import parse as url_parse
from urllib import request as url_request


_WIKIPEDIA_API = "https://en.wikipedia.org/w/rest.php/v1/search/page"
_USER_AGENT = "Vess/0.1 (local personal assistant)"


@dataclass(frozen=True)
class WikipediaResult:
    title: str
    excerpt: str
    url: str


class WikipediaSearchClient:
    """Read one plain-text introductory result from a fixed Wikipedia endpoint."""

    MAX_RESPONSE_BYTES = 256_000

    def __init__(
        self,
        *,
        opener: Callable[..., Any] = url_request.urlopen,
        timeout_seconds: float = 4.0,
    ) -> None:
        self._opener = opener
        self._timeout_seconds = min(max(float(timeout_seconds), 1.0), 8.0)

    def lookup(self, query: str) -> WikipediaResult | None:
        params = url_parse.urlencode(
            {
                "q": query,
                "limit": 3,
            }
        )
        request = url_request.Request(
            f"{_WIKIPEDIA_API}?{params}",
            headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
            method="GET",
        )
        response = self._opener(request, timeout=self._timeout_seconds)
        try:
            raw = response.read(self.MAX_RESPONSE_BYTES + 1)
        finally:
            response.close()
        if len(raw) > self.MAX_RESPONSE_BYTES:
            raise RuntimeError("Wikipedia response was too large")
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise RuntimeError("Wikipedia returned an invalid response") from error

        pages = body.get("pages", []) if isinstance(body, dict) else []
        if not isinstance(pages, list) or not pages:
            return None
        candidates = [page for page in pages if isinstance(page, dict)]
        if not candidates:
            return None
        page = (
            max(candidates, key=lambda candidate: _title_score(query, candidate))
            if "*" in query
            else candidates[0]
        )
        title = page.get("title")
        description = page.get("description")
        extract = page.get("excerpt")
        if not isinstance(title, str) or not title.strip():
            return None
        if isinstance(description, str) and description.strip():
            excerpt = " ".join(description.split()).rstrip(" .")
        else:
            plain_extract = (
                re.sub(r"<[^>]+>", "", html.unescape(extract))
                if isinstance(extract, str)
                else ""
            )
            excerpt = _first_spoken_sentence(plain_extract)
        article = url_parse.quote(title.strip().replace(" ", "_"), safe="()_-.")
        return WikipediaResult(
            title=title.strip(),
            excerpt=excerpt,
            url=f"https://en.wikipedia.org/wiki/{article}",
        )


def _first_spoken_sentence(value: str, max_characters: int = 240) -> str:
    plain = " ".join(value.split())
    if not plain:
        return ""
    match = re.search(r"[.!?](?:\s|$)", plain)
    sentence = plain[: match.end()].strip() if match is not None else plain
    if len(sentence) <= max_characters:
        return sentence
    shortened = sentence[: max_characters + 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{shortened}."


def _title_score(query: str, page: dict[str, object]) -> float:
    title = page.get("title")
    if not isinstance(title, str):
        return 0.0
    needle = _comparison_text(query.replace("*", ""))
    candidate = _comparison_text(title)
    if not needle or not candidate:
        return 0.0
    return SequenceMatcher(None, needle, candidate).ratio()


def _comparison_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))
