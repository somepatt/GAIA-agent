from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import httpx
from pydantic import BaseModel, Field, HttpUrl, ValidationError, field_validator
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model

# -------------------------
# Shared utilities
# -------------------------

TEXT_FILE_EXTS = {
    ".txt", ".md", ".rst", ".log",
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg",
    ".csv", ".tsv",
    ".html", ".css",
}

BINARY_OFFICE_EXTS = {".xlsx", ".xlsm", ".xls", ".docx", ".pptx"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".mov", ".mkv"}

DEFAULT_HTTP_TIMEOUT_S = float(os.getenv("HTTP_TIMEOUT_S", "25"))


class ToolError(RuntimeError):
    """User-friendly tool error."""


def _require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise ToolError(f"Missing required environment variable: {name}")
    return v


def _read_bytes(path: Union[str, Path], max_bytes: int) -> bytes:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise ToolError(f"File not found: {p}")
    if not p.is_file():
        raise ToolError(f"Not a file: {p}")
    size = p.stat().st_size
    if size > max_bytes:
        raise ToolError(f"File too large ({size} bytes). Limit is {max_bytes} bytes.")
    return p.read_bytes()


def _read_text(path: Union[str, Path], max_chars: int) -> str:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise ToolError(f"File not found: {p}")
    if not p.is_file():
        raise ToolError(f"Not a file: {p}")
    # Prefer utf-8, fallback latin-1
    data = p.read_bytes()
    for enc in ("utf-8", "utf-16", "cp1251", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ToolError("Could not decode file as text (unknown encoding).")

    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n...[TRUNCATED]..."
    return text


def _http_client() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(DEFAULT_HTTP_TIMEOUT_S))


def _safe_truncate(s: Optional[str], limit: int) -> Optional[str]:
    if s is None:
        return None
    if len(s) <= limit:
        return s
    return s[:limit] + "\n...[TRUNCATED]..."


# -------------------------
# Tavily Web Search Tool (HTTP)
# -------------------------

SearchDepth = Literal["basic", "advanced"]
Topic = Literal["general", "news"]


class TavilySearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=400)
    max_results: int = Field(default=8, ge=1, le=20)
    search_depth: SearchDepth = Field(default="advanced")
    include_answer: bool = Field(default=False)
    include_raw_content: bool = Field(default=False)
    include_images: bool = Field(default=False)
    include_domains: Optional[List[str]] = Field(default=None)
    exclude_domains: Optional[List[str]] = Field(default=None)
    topic: Topic = Field(default="general")
    days: Optional[int] = Field(default=None, ge=1, le=365)

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def _norm_domains(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if not v:
            return None
        out: List[str] = []
        for d in v:
            d = d.strip().lower()
            if d:
                out.append(d)
        return out or None


class TavilyResult(BaseModel):
    title: str
    url: HttpUrl
    content: Optional[str] = None
    score: Optional[float] = None
    raw_content: Optional[str] = None


class TavilySearchOutput(BaseModel):
    query: str
    answer: Optional[str] = None
    results: List[TavilyResult] = Field(default_factory=list)
    images: Optional[List[HttpUrl]] = None
    response_time_ms: int


@dataclass(frozen=True)
class TavilyClientConfig:
    api_key: str
    base_url: str = "https://api.tavily.com"
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S
    max_retries: int = 2
    backoff_s: float = 0.7


class TavilyClient:
    def __init__(self, cfg: TavilyClientConfig):
        self._cfg = cfg

    def search(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self._cfg.base_url.rstrip('/')}/search"
        last_err: Optional[Exception] = None

        for attempt in range(self._cfg.max_retries + 1):
            try:
                with httpx.Client(timeout=httpx.Timeout(self._cfg.timeout_s)) as client:
                    r = client.post(url, json=payload, headers={"Content-Type": "application/json"})
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient Tavily error: {r.status_code}",
                        request=r.request,
                        response=r,
                    )
                r.raise_for_status()
                return r.json()
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
                last_err = e
                if attempt >= self._cfg.max_retries:
                    break
                time.sleep(self._cfg.backoff_s * (2**attempt))

        raise ToolError(f"Tavily request failed after retries: {last_err}") from last_err


def _tavily_client() -> TavilyClient:
    api_key = _require_env("TAVILY_API_KEY")
    return TavilyClient(TavilyClientConfig(api_key=api_key))


@tool("web_search_tavily", args_schema=TavilySearchInput)
def web_search_tavily(
    query: str,
    max_results: int = 8,
    search_depth: SearchDepth = "advanced",
    include_answer: bool = False,
    include_raw_content: bool = False,
    include_images: bool = False,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    topic: Topic = "general",
    days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Web search via Tavily (HTTP). Returns normalized results with URLs and snippets.
    Notes:
      - For current events use topic="news" and days=N.
      - include_raw_content can be very large; use sparingly.
    """
    t0 = time.time()

    try:
        validated = TavilySearchInput(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_answer=include_answer,
            include_raw_content=include_raw_content,
            include_images=include_images,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            topic=topic,
            days=days,
        )
    except ValidationError as e:
        raise ToolError(f"Invalid input: {e}") from e

    client = _tavily_client()
    payload: Dict[str, Any] = {
        "api_key": _require_env("TAVILY_API_KEY"),
        "query": validated.query,
        "max_results": validated.max_results,
        "search_depth": validated.search_depth,
        "include_answer": validated.include_answer,
        "include_raw_content": validated.include_raw_content,
        "include_images": validated.include_images,
        "topic": validated.topic,
    }
    if validated.include_domains:
        payload["include_domains"] = validated.include_domains
    if validated.exclude_domains:
        payload["exclude_domains"] = validated.exclude_domains
    if validated.topic == "news" and validated.days is not None:
        payload["days"] = validated.days

    raw = client.search(payload)

    results_out: List[Dict[str, Any]] = []
    for r in raw.get("results", []) or []:
        results_out.append(
            {
                "title": r.get("title") or "",
                "url": r.get("url") or "",
                "content": _safe_truncate(r.get("content"), 3_000),
                "score": r.get("score"),
                "raw_content": _safe_truncate(r.get("raw_content"), 12_000) if include_raw_content else None,
            }
        )

    out = {
        "query": validated.query,
        "answer": raw.get("answer") if include_answer else None,
        "results": results_out,
        "images": raw.get("images") if include_images else None,
        "response_time_ms": int((time.time() - t0) * 1000),
    }

    # Guard against API drift
    TavilySearchOutput.model_validate(out)
    return out


# -------------------------
# File reading / parsing tools
# -------------------------

class ReadFileInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=4096)
    max_chars: int = Field(default=200_000, ge=1_000, le=2_000_000)


class ReadFileOutput(BaseModel):
    path: str
    kind: Literal["text", "pdf_text", "xlsx_text", "unknown"]
    text: str


@tool("read_file", args_schema=ReadFileInput)
def read_file(path: str, max_chars: int = 200_000) -> Dict[str, Any]:
    """
    Read a local file (.txt, .py, .md, .json, .yaml, .csv, .pdf, .xlsx, etc.) and return extracted text.
    - For PDFs: extracts text via pypdf if installed.
    - For XLSX: extracts a compact textual representation via openpyxl if installed.
    """
    p = Path(path).expanduser().resolve()
    ext = p.suffix.lower()

    if ext in TEXT_FILE_EXTS:
        text = _read_text(p, max_chars=max_chars)
        out = {"path": str(p), "kind": "text", "text": text}
        ReadFileOutput.model_validate(out)
        return out

    if ext in PDF_EXTS:
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as e:
            raise ToolError("pypdf is required to read PDFs. Install: pip install pypdf") from e

        data = _read_bytes(p, max_bytes=50 * 1024 * 1024)
        reader = PdfReader(io.BytesIO(data))
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        text = "\n\n".join(parts).strip()
        text = _safe_truncate(text, max_chars) or ""
        out = {"path": str(p), "kind": "pdf_text", "text": text}
        ReadFileOutput.model_validate(out)
        return out

    if ext in {".xlsx"}:
        try:
            import openpyxl  # type: ignore
        except Exception as e:
            raise ToolError("openpyxl is required to read .xlsx. Install: pip install openpyxl") from e

        wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
        chunks: List[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            chunks.append(f"# Sheet: {sheet_name}")
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                row_count += 1
                if row_count > 2000:
                    chunks.append("...[TRUNCATED ROWS]...")
                    break
                cells = ["" if v is None else str(v) for v in row]
                if any(c.strip() for c in cells):
                    chunks.append("\t".join(cells))
        text = "\n".join(chunks)
        text = _safe_truncate(text, max_chars) or ""
        out = {"path": str(p), "kind": "xlsx_text", "text": text}
        ReadFileOutput.model_validate(out)
        return out

    # Fallback (unknown)
    out = {
        "path": str(p),
        "kind": "unknown",
        "text": f"Unsupported file type: {ext}. Supported: text files, .pdf (requires pypdf), .xlsx (requires openpyxl).",
    }
    ReadFileOutput.model_validate(out)
    return out


# -------------------------
# Multimodal: image -> text, audio -> text (LLM-backed)
# -------------------------

class ImageToTextInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=4096)
    prompt: str = Field(
        default="Extract all relevant text and describe the image content precisely.",
        max_length=2_000,
    )
    max_bytes: int = Field(default=10 * 1024 * 1024, ge=1_000_000, le=40 * 1024 * 1024)


class ImageToTextOutput(BaseModel):
    path: str
    text: str


def _vision_model_name() -> str:
    # Prefer separate vision model if you want (e.g. openai:gpt-4o-mini, openai:gpt-4.1, etc.)
    return os.getenv("VISION_MODEL", os.getenv("AGENT_MODEL", "openai:gpt-4o-mini"))


@tool("image_to_text", args_schema=ImageToTextInput)
def image_to_text(path: str, prompt: str = "Extract all relevant text and describe the image content precisely.", max_bytes: int = 10 * 1024 * 1024) -> Dict[str, Any]:
    """
    Read an image file and extract text/description using a multimodal chat model.
    Requires:
      - A model that supports vision via init_chat_model(...).
    """
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() not in IMAGE_EXTS:
        raise ToolError(f"Not an image file: {p.suffix}")
    img_bytes = _read_bytes(p, max_bytes=max_bytes)

    model = init_chat_model(_vision_model_name())
    # Provider-specific: many models accept "image_url" with base64 data URLs
    # This is the most portable pattern across providers in LangChain.
    import base64
    b64 = base64.b64encode(img_bytes).decode("ascii")
    data_url = f"data:image/{p.suffix.lstrip('.').lower()};base64,{b64}"

    msg = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    resp = model.invoke(msg)
    text = (getattr(resp, "content", None) or "").strip()
    text = _safe_truncate(text, 60_000) or ""

    out = {"path": str(p), "text": text}
    ImageToTextOutput.model_validate(out)
    return out


class AudioToTextInput(BaseModel):
    path: str = Field(..., min_length=1, max_length=4096)
    language: Optional[str] = Field(default=None, description="Optional BCP-47 or ISO language hint (e.g. 'en', 'ru').")
    max_bytes: int = Field(default=40 * 1024 * 1024, ge=1_000_000, le=200 * 1024 * 1024)


class AudioToTextOutput(BaseModel):
    path: str
    transcript: str


def _speech_model_name() -> str:
    # You can point it to a provider speech model if available;
    # otherwise set to the same as AGENT_MODEL if your provider supports audio input.
    return os.getenv("SPEECH_MODEL", os.getenv("AGENT_MODEL", "openai:gpt-4o-mini"))


@tool("audio_to_text", args_schema=AudioToTextInput)
def audio_to_text(path: str, language: Optional[str] = None, max_bytes: int = 40 * 1024 * 1024) -> Dict[str, Any]:
    """
    Transcribe an audio/video file to text.
    Strategy:
      - If OPENAI_API_KEY is set, uses OpenAI's transcription endpoint via `openai` package (recommended).
      - Otherwise tries an LLM-audio-capable model (provider-dependent). If not supported, returns a clear error.
    """
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() not in AUDIO_EXTS:
        raise ToolError(f"Not an audio/video file: {p.suffix}")
    audio_bytes = _read_bytes(p, max_bytes=max_bytes)

    # Prefer OpenAI Whisper-style transcription if available
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:
            raise ToolError("Install OpenAI SDK for transcription: pip install openai") from e

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        # Model name configurable
        stt_model = os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")
        file_obj = io.BytesIO(audio_bytes)
        file_obj.name = p.name  # some SDKs rely on filename
        kwargs: Dict[str, Any] = {}
        if language:
            kwargs["language"] = language

        try:
            tr = client.audio.transcriptions.create(
                model=stt_model,
                file=file_obj,
                **kwargs,
            )
            transcript = (getattr(tr, "text", None) or "").strip()
        except Exception as e:
            raise ToolError(f"Transcription failed: {e}") from e

        out = {"path": str(p), "transcript": _safe_truncate(transcript, 200_000) or ""}
        AudioToTextOutput.model_validate(out)
        return out

    # Fallback: provider-dependent LLM audio input
    raise ToolError(
        "No OPENAI_API_KEY found for transcription. "
        "Set OPENAI_API_KEY (recommended) or implement provider-specific audio input."
    )


# -------------------------
# YouTube: transcript + summary
# -------------------------

class YouTubeTranscriptInput(BaseModel):
    url: HttpUrl
    language_preference: Optional[List[str]] = Field(default=None, description="Preferred languages, e.g. ['ru','en'].")


class YouTubeTranscriptOutput(BaseModel):
    url: HttpUrl
    video_id: str
    transcript: str


_YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|embed/)([A-Za-z0-9_-]{6,})")


def _extract_youtube_id(url: str) -> str:
    m = _YT_ID_RE.search(url)
    if not m:
        raise ToolError("Could not extract YouTube video id from URL.")
    return m.group(1)


@tool("youtube_get_transcript", args_schema=YouTubeTranscriptInput)
def youtube_get_transcript(url: str, language_preference: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Fetch YouTube transcript (subtitles) using youtube_transcript_api if available,
    otherwise tries yt-dlp (if installed) to pull subtitles.
    Returns plain transcript text.
    """
    vid = _extract_youtube_id(url)

    # 1) youtube_transcript_api
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore
        from youtube_transcript_api.formatters import TextFormatter  # type: ignore

        langs = language_preference or ["ru", "en"]
        transcript_list = YouTubeTranscriptApi.list_transcripts(vid)
        # try preferred languages
        transcript = None
        for l in langs:
            try:
                transcript = transcript_list.find_transcript([l])
                break
            except Exception:
                continue
        if transcript is None:
            # fallback: first available
            transcript = transcript_list.find_transcript([t.language_code for t in transcript_list])

        data = transcript.fetch()
        formatter = TextFormatter()
        text = formatter.format_transcript(data)
        out = {"url": url, "video_id": vid, "transcript": _safe_truncate(text, 250_000) or ""}
        YouTubeTranscriptOutput.model_validate(out)
        return out
    except ImportError:
        pass
    except Exception as e:
        raise ToolError(f"Failed to fetch transcript via youtube_transcript_api: {e}") from e

    # 2) yt-dlp fallback
    try:
        import yt_dlp  # type: ignore
    except Exception as e:
        raise ToolError(
            "Install one of: youtube_transcript_api (recommended) or yt-dlp for transcript fetching. "
            "pip install youtube_transcript_api yt-dlp"
        ) from e

    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitlesformat": "vtt",
        "subtitleslangs": language_preference or ["ru", "en"],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        # Try to locate subtitles in info dict
        subs = info.get("subtitles") or info.get("automatic_captions") or {}
        # Pick first language we have
        picked_lang = None
        for l in (language_preference or ["ru", "en"]):
            if l in subs:
                picked_lang = l
                break
        if picked_lang is None and subs:
            picked_lang = next(iter(subs.keys()))
        if not picked_lang:
            raise ToolError("No subtitles available for this video.")

        entries = subs[picked_lang]
        # pick first vtt
        vtt_url = None
        for e in entries:
            if e.get("ext") == "vtt" and e.get("url"):
                vtt_url = e["url"]
                break
        if not vtt_url:
            raise ToolError("Could not find VTT subtitles URL.")

    with _http_client() as client:
        r = client.get(vtt_url)
        r.raise_for_status()
        vtt = r.text

    # Strip VTT timestamps
    text_lines = []
    for line in vtt.splitlines():
        line = line.strip()
        if not line or "-->" in line or line.startswith(("WEBVTT", "Kind:", "Language:")):
            continue
        text_lines.append(line)
    text = "\n".join(text_lines)

    out = {"url": url, "video_id": vid, "transcript": _safe_truncate(text, 250_000) or ""}
    YouTubeTranscriptOutput.model_validate(out)
    return out


class SummarizeTextInput(BaseModel):
    text: str = Field(..., min_length=1)
    instructions: str = Field(
        default="Summarize concisely, preserve key facts, and include action items if present.",
        max_length=2_000,
    )
    max_output_chars: int = Field(default=10_000, ge=500, le=50_000)


class SummarizeTextOutput(BaseModel):
    summary: str


@tool("summarize_text", args_schema=SummarizeTextInput)
def summarize_text(text: str, instructions: str = "Summarize concisely, preserve key facts, and include action items if present.", max_output_chars: int = 10_000) -> Dict[str, Any]:
    """
    Summarize a given text using the agent model (or a separate summarizer model).
    Useful as a building block for long documents, transcripts, etc.
    """
    model_name = os.getenv("SUMMARIZER_MODEL", os.getenv("AGENT_MODEL", "openai:gpt-4o-mini"))
    model = init_chat_model(model_name)

    # Keep prompt stable and explicit
    prompt = (
        "You are a careful summarizer.\n"
        f"Instructions:\n{instructions}\n\n"
        "Text:\n"
        f"{text}\n"
    )
    resp = model.invoke([{"role": "user", "content": prompt}])
    summary = (getattr(resp, "content", None) or "").strip()
    summary = _safe_truncate(summary, max_output_chars) or ""
    out = {"summary": summary}
    SummarizeTextOutput.model_validate(out)
    return out


class YouTubeSummarizeInput(BaseModel):
    url: HttpUrl
    language_preference: Optional[List[str]] = None
    instructions: str = Field(
        default="Summarize the video. Include: main thesis, key points, any numbers/dates, and 5 bullet takeaways.",
        max_length=2_000,
    )


class YouTubeSummarizeOutput(BaseModel):
    url: HttpUrl
    video_id: str
    summary: str


@tool("youtube_summarize", args_schema=YouTubeSummarizeInput)
def youtube_summarize(url: str, language_preference: Optional[List[str]] = None, instructions: str = "Summarize the video. Include: main thesis, key points, any numbers/dates, and 5 bullet takeaways.") -> Dict[str, Any]:
    """
    Fetch transcript and summarize a YouTube video.
    """
    tr = youtube_get_transcript(url=url, language_preference=language_preference)
    text = tr["transcript"]
    summ = summarize_text(text=text, instructions=instructions, max_output_chars=12_000)
    out = {"url": url, "video_id": tr["video_id"], "summary": summ["summary"]}
    YouTubeSummarizeOutput.model_validate(out)
    return out


# -------------------------
# arXiv: fetch metadata + summarize
# -------------------------

class ArxivFetchInput(BaseModel):
    arxiv_id_or_url: str = Field(..., min_length=3, max_length=512)
    include_abstract: bool = True
    include_pdf_text: bool = False
    max_pdf_chars: int = Field(default=250_000, ge=10_000, le=2_000_000)


class ArxivFetchOutput(BaseModel):
    arxiv_id: str
    title: Optional[str] = None
    authors: Optional[List[str]] = None
    abstract: Optional[str] = None
    pdf_url: Optional[HttpUrl] = None
    pdf_text: Optional[str] = None


_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_ARXIV_ABS_RE = re.compile(r"arxiv\.org/abs/([^/?#]+)")
_ARXIV_PDF_RE = re.compile(r"arxiv\.org/pdf/([^/?#]+)")


def _extract_arxiv_id(s: str) -> str:
    s = s.strip()
    m = _ARXIV_ABS_RE.search(s) or _ARXIV_PDF_RE.search(s)
    if m:
        return m.group(1)
    m2 = _ARXIV_ID_RE.search(s)
    if m2:
        return m2.group(0)
    raise ToolError("Could not extract arXiv id from input.")


def _fetch_arxiv_metadata_http(arxiv_id: str) -> Tuple[Optional[str], Optional[List[str]], Optional[str]]:
    """
    Minimal arXiv API via Atom feed.
    """
    url = "http://export.arxiv.org/api/query"
    params = {"search_query": f"id:{arxiv_id}", "start": 0, "max_results": 1}

    with _http_client() as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        xml = r.text

    # Very small XML parsing without extra deps
    title = re.search(r"<title>(.*?)</title>", xml, flags=re.S)
    summary = re.search(r"<summary>(.*?)</summary>", xml, flags=re.S)
    authors = re.findall(r"<name>(.*?)</name>", xml, flags=re.S)

    # Atom feed has a first <title> for the feed itself — naive parsing:
    # take the second occurrence if exists
    titles = re.findall(r"<title>(.*?)</title>", xml, flags=re.S)
    paper_title = None
    if len(titles) >= 2:
        paper_title = re.sub(r"\s+", " ", titles[1]).strip()

    abstract = None
    if summary:
        abstract = re.sub(r"\s+", " ", summary.group(1)).strip()

    authors_clean = [re.sub(r"\s+", " ", a).strip() for a in authors] if authors else None
    return paper_title, authors_clean, abstract


def _download_arxiv_pdf_text(arxiv_id: str, max_chars: int) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as e:
        raise ToolError("pypdf is required to extract PDF text. Install: pip install pypdf") from e

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    with _http_client() as client:
        r = client.get(pdf_url)
        r.raise_for_status()
        data = r.content

    reader = PdfReader(io.BytesIO(data))
    parts: List[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    text = "\n\n".join(parts).strip()
    return _safe_truncate(text, max_chars) or ""


@tool("arxiv_fetch", args_schema=ArxivFetchInput)
def arxiv_fetch(arxiv_id_or_url: str, include_abstract: bool = True, include_pdf_text: bool = False, max_pdf_chars: int = 250_000) -> Dict[str, Any]:
    """
    Fetch arXiv metadata (title/authors/abstract) and optionally PDF text.
    """
    arxiv_id = _extract_arxiv_id(arxiv_id_or_url)
    title, authors, abstract = _fetch_arxiv_metadata_http(arxiv_id)

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    pdf_text = None
    if include_pdf_text:
        pdf_text = _download_arxiv_pdf_text(arxiv_id, max_chars=max_pdf_chars)

    out = {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "abstract": abstract if include_abstract else None,
        "pdf_url": pdf_url,
        "pdf_text": pdf_text,
    }
    ArxivFetchOutput.model_validate(out)
    return out


class ArxivSummarizeInput(BaseModel):
    arxiv_id_or_url: str
    instructions: str = Field(
        default="Summarize the paper: problem, method, key contributions, results, limitations, and practical takeaways.",
        max_length=2_000,
    )


class ArxivSummarizeOutput(BaseModel):
    arxiv_id: str
    title: Optional[str] = None
    summary: str


@tool("arxiv_summarize", args_schema=ArxivSummarizeInput)
def arxiv_summarize(arxiv_id_or_url: str, instructions: str = "Summarize the paper: problem, method, key contributions, results, limitations, and practical takeaways.") -> Dict[str, Any]:
    """
    Fetch arXiv (metadata + pdf text) and summarize.
    """
    data = arxiv_fetch(arxiv_id_or_url=arxiv_id_or_url, include_abstract=True, include_pdf_text=True, max_pdf_chars=220_000)
    # Prefer pdf_text if present, else abstract
    base = data.get("pdf_text") or data.get("abstract") or ""
    if not base.strip():
        raise ToolError("No text available to summarize (no abstract/pdf text).")
    summ = summarize_text(text=base, instructions=instructions, max_output_chars=14_000)
    out = {"arxiv_id": data["arxiv_id"], "title": data.get("title"), "summary": summ["summary"]}
    ArxivSummarizeOutput.model_validate(out)
    return out


# -------------------------
# Generic: URL fetch (for small pages)
# -------------------------

class FetchUrlInput(BaseModel):
    url: HttpUrl
    max_chars: int = Field(default=120_000, ge=5_000, le=500_000)


class FetchUrlOutput(BaseModel):
    url: HttpUrl
    text: str


@tool("fetch_url_text", args_schema=FetchUrlInput)
def fetch_url_text(url: str, max_chars: int = 120_000) -> Dict[str, Any]:
    """
    Fetch a URL and return text (HTML stripped roughly).
    Not a full web scraper — intended for small pages or direct text endpoints.
    """
    url_str = str(url)
    with _http_client() as client:
        r = client.get(url_str, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")
        data = r.text

    # Simple HTML stripping; for heavy use, integrate trafilatura/readability-lxml.
    data = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", data)
    data = re.sub(r"(?is)<.*?>", " ", data)
    data = re.sub(r"\s+", " ", data).strip()

    data = _safe_truncate(data, max_chars) or ""
    out = {"url": url_str, "text": data}
    FetchUrlOutput.model_validate(out)
    return out


# -------------------------
# Optional MCP tool loading (extensible)
# -------------------------

def _load_mcp_tools() -> List[Any]:
    """
    Optional: load tools from MCP servers.
    Enable by setting env:
      MCP_SERVERS_JSON='[{"name":"myserver","command":"...","args":[...]}]'
    and installing:
      pip install langchain-mcp-adapters
    This returns LangChain-compatible tools if available.
    """
    spec = os.getenv("MCP_SERVERS_JSON")
    if not spec:
        return []

    try:
        from langchain_mcp_adapters import MCPClient  # type: ignore
    except Exception:
        # Keep optional
        return []

    try:
        servers = json.loads(spec)
        if not isinstance(servers, list):
            raise ValueError("MCP_SERVERS_JSON must be a JSON list.")
    except Exception:
        return []

    tools: List[Any] = []
    for srv in servers:
        try:
            client = MCPClient.from_dict(srv)
            tools.extend(client.tools)
        except Exception:
            continue
    return tools


# -------------------------
# Tool registry
# -------------------------

def get_tools() -> List[Any]:
    """
    Return all LangChain tools used by the agent.
    Keep this as the single source of truth for tool registration.
    """
    base_tools: List[Any] = [
        web_search_tavily,
        fetch_url_text,
        read_file,
        image_to_text,
        audio_to_text,
        summarize_text,
        youtube_get_transcript,
        youtube_summarize,
        arxiv_fetch,
        arxiv_summarize,
    ]
    # Optional MCP tools
    base_tools.extend(_load_mcp_tools())
    return base_tools