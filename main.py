#!/usr/bin/env python3
"""
Generate an exhaustive, README-based + dependency-informed resume KB report of a GitHub user's repos,
using Google Gemini (via google-genai).

Install:
  pip install -U requests google-genai

Auth:
  export GEMINI_API_KEY="YOUR_KEY"      # Gemini Developer API key
  export GITHUB_TOKEN="ghp_..."         # optional, improves GitHub rate limits

Usage:
  python github_repo_resume_kb.py GalexyBrain > report.md

Optional flags:
  --model gemini-2.5-flash
  --batch-size 6
  --skip-forks
  --cache .repo_kb_cache.json
  --force
  --log-level INFO
  --log-file run.log
  --github-min-interval-ms 250
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

# Gemini (Google Gen AI SDK)
from google import genai  # pip install google-genai

GITHUB_API = "https://api.github.com"

LOG = logging.getLogger("repo-resume-kb")

# Optional throttle between GitHub requests (helps avoid secondary rate limits)
_GITHUB_MIN_INTERVAL_S: float = 0.0
_LAST_GITHUB_REQUEST_T: float = 0.0


# -----------------------------
# Logging setup
# -----------------------------
def setup_logging(*, level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Configure logging to stderr and optionally to a file.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level!r}")

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Clear existing handlers (avoid duplicate logs in some environments)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(stream=sys.stderr)
    sh.setLevel(numeric_level)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(numeric_level)
        fh.setFormatter(fmt)
        root.addHandler(fh)

    # Reduce third-party noise
    logging.getLogger("urllib3").setLevel(max(numeric_level, logging.WARNING))


def set_github_throttle(min_interval_ms: int) -> None:
    """
    Set a minimum delay between GitHub HTTP requests to reduce chances of secondary rate limits.
    """
    global _GITHUB_MIN_INTERVAL_S, _LAST_GITHUB_REQUEST_T
    _GITHUB_MIN_INTERVAL_S = max(0.0, float(min_interval_ms) / 1000.0)
    _LAST_GITHUB_REQUEST_T = 0.0


def _throttle_github_requests() -> None:
    global _LAST_GITHUB_REQUEST_T
    if _GITHUB_MIN_INTERVAL_S <= 0:
        return
    now = time.monotonic()
    elapsed = now - _LAST_GITHUB_REQUEST_T
    if elapsed < _GITHUB_MIN_INTERVAL_S:
        time.sleep(_GITHUB_MIN_INTERVAL_S - elapsed)
    _LAST_GITHUB_REQUEST_T = time.monotonic()


# -----------------------------
# Data models
# -----------------------------
@dataclass(frozen=True)
class Repo:
    name: str
    full_name: str
    html_url: str
    description: str
    language: str
    fork: bool
    archived: bool
    default_branch: str


@dataclass
class RepoEvidence:
    repo: Repo
    languages: Dict[str, int]
    readme_excerpt: str
    detected_stack: List[str]               # "allowed" tech stack items (evidence-backed)
    stack_evidence: Dict[str, List[str]]    # item -> list of sources (paths or "README"/"languages"/etc.)
    key_files_used: List[str]               # which files were parsed/scanned


# -----------------------------
# HTTP helpers
# -----------------------------
@lru_cache(maxsize=1)
def _github_session() -> requests.Session:
    s = requests.Session()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "repo-resume-kb-reporter",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    s.headers.update(headers)
    return s


def _safe_resp_message(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            return data["message"]
    except Exception:
        pass
    txt = (resp.text or "").strip()
    return txt[:200] if txt else ""


def _is_secondary_limit_or_abuse(resp: requests.Response) -> bool:
    if resp.status_code not in (403, 429):
        return False
    msg = _safe_resp_message(resp).lower()
    if "secondary rate limit" in msg:
        return True
    if "abuse detection mechanism" in msg:
        return True
    if resp.headers.get("Retry-After"):
        return True
    return False


def _request_with_retries(
    s: requests.Session,
    method: str,
    url: str,
    *,
    params: Optional[dict] = None,
    timeout: int = 30,
    max_retries: int = 6,
) -> requests.Response:
    """
    Retries:
      - Network errors (requests exceptions)
      - Primary rate limits (X-RateLimit-Remaining == 0)
      - Secondary rate limits / abuse detection (Retry-After or message)
      - Transient 5xx
    """
    backoff = 1.0
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            _throttle_github_requests()
            LOG.debug("HTTP %s %s params=%s attempt=%d/%d", method, url, params, attempt, max_retries)
            resp = s.request(method, url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            sleep_s = min(60, backoff + random.random())
            LOG.warning(
                "HTTP error on %s %s (attempt %d/%d): %s | sleeping %.1fs",
                method,
                url,
                attempt,
                max_retries,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)
            backoff *= 2
            continue

        # Primary rate limit: remaining == 0
        if resp.status_code in (403, 429) and resp.headers.get("X-RateLimit-Remaining") == "0":
            reset = resp.headers.get("X-RateLimit-Reset")
            sleep_s = 60
            if reset:
                try:
                    sleep_s = max(1, int(reset) - int(time.time()) + 2)
                except ValueError:
                    sleep_s = 60
            sleep_s = int(min(300, sleep_s))  # cap to 5 min per loop
            LOG.warning(
                "GitHub primary rate limit hit: %s %s (attempt %d/%d). Sleeping %ds. msg=%s",
                method,
                url,
                attempt,
                max_retries,
                sleep_s,
                _safe_resp_message(resp),
            )
            time.sleep(sleep_s)
            backoff = max(backoff, 2.0)
            continue

        # Secondary rate limit / abuse detection
        if _is_secondary_limit_or_abuse(resp):
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    sleep_s = max(1, int(retry_after))
                except ValueError:
                    sleep_s = 60
            else:
                sleep_s = 60

            # Jitter to avoid synchronized retries
            sleep_s = int(min(300, sleep_s + random.randint(0, 3)))

            LOG.warning(
                "GitHub secondary limit/abuse protection: %s %s (attempt %d/%d). Sleeping %ds. msg=%s",
                method,
                url,
                attempt,
                max_retries,
                sleep_s,
                _safe_resp_message(resp),
            )
            time.sleep(sleep_s)
            backoff = max(backoff * 1.8, 2.0)
            continue

        # Retry transient 5xx
        if 500 <= resp.status_code <= 599:
            sleep_s = min(60, backoff + random.random())
            LOG.warning(
                "GitHub 5xx: %s %s -> %d (attempt %d/%d). Sleeping %.1fs",
                method,
                url,
                resp.status_code,
                attempt,
                max_retries,
                sleep_s,
            )
            time.sleep(sleep_s)
            backoff *= 2
            continue

        LOG.debug("HTTP %s %s -> %s", method, url, resp.status_code)
        return resp

    if last_exc is not None:
        raise last_exc

    return resp  # type: ignore[return-value]


def _github_entity_type(username: str) -> str:
    """
    Returns "User", "Organization", or "Unknown".
    """
    s = _github_session()
    url = f"{GITHUB_API}/users/{username}"
    resp = _request_with_retries(s, "GET", url)
    if resp.status_code == 404:
        return "Unknown"
    resp.raise_for_status()
    data = resp.json() or {}
    t = data.get("type")
    return t if isinstance(t, str) and t else "Unknown"


# -----------------------------
# GitHub fetchers (fail-soft on 403/404)
# -----------------------------
def list_repos(username: str, *, skip_forks: bool) -> List[Repo]:
    s = _github_session()
    out: List[Repo] = []

    entity_type = _github_entity_type(username)
    if entity_type == "Organization":
        base_url = f"{GITHUB_API}/orgs/{username}/repos"
    else:
        base_url = f"{GITHUB_API}/users/{username}/repos"

    LOG.info("Listing repos for %s (%s) via %s", username, entity_type, base_url)

    page = 1
    while True:
        resp = _request_with_retries(s, "GET", base_url, params={"per_page": 100, "page": page})
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        for r in data:
            if skip_forks and bool(r.get("fork")):
                continue
            out.append(
                Repo(
                    name=r.get("name", ""),
                    full_name=r.get("full_name", ""),
                    html_url=r.get("html_url", ""),
                    description=r.get("description") or "",
                    language=r.get("language") or "",
                    fork=bool(r.get("fork")),
                    archived=bool(r.get("archived")),
                    default_branch=r.get("default_branch") or "main",
                )
            )
        page += 1

    out.sort(key=lambda x: x.name.lower())
    LOG.info("Found %d repos (skip_forks=%s)", len(out), skip_forks)
    return out


def fetch_repo_languages(owner: str, repo: str) -> Dict[str, int]:
    s = _github_session()
    url = f"{GITHUB_API}/repos/{owner}/{repo}/languages"
    resp = _request_with_retries(s, "GET", url)

    if resp.status_code in (403, 404):
        LOG.warning(
            "Skipping languages for %s/%s (status=%d): %s",
            owner,
            repo,
            resp.status_code,
            _safe_resp_message(resp),
        )
        return {}

    resp.raise_for_status()
    data = resp.json() or {}
    return data if isinstance(data, dict) else {}


def fetch_readme_markdown(owner: str, repo: str, ref: str) -> str:
    s = _github_session()
    url = f"{GITHUB_API}/repos/{owner}/{repo}/readme"
    resp = _request_with_retries(s, "GET", url, params={"ref": ref})

    if resp.status_code in (403, 404):
        LOG.debug("README unavailable: %s/%s (ref=%s, status=%d)", owner, repo, ref, resp.status_code)
        return ""

    resp.raise_for_status()
    payload = resp.json() or {}
    content_b64 = payload.get("content", "")
    if not content_b64:
        return ""

    try:
        return base64.b64decode(content_b64).decode("utf-8", errors="replace")
    except Exception as exc:
        LOG.debug("Failed to decode README: %s/%s (%s)", owner, repo, exc)
        return ""


def fetch_branch_tree_sha(owner: str, repo: str, branch: str) -> Optional[str]:
    s = _github_session()
    url = f"{GITHUB_API}/repos/{owner}/{repo}/branches/{branch}"
    resp = _request_with_retries(s, "GET", url)

    if resp.status_code in (403, 404):
        LOG.debug("Branch unavailable: %s/%s (branch=%s, status=%d)", owner, repo, branch, resp.status_code)
        return None

    resp.raise_for_status()
    data = resp.json() or {}
    try:
        return data["commit"]["commit"]["tree"]["sha"]
    except Exception:
        LOG.debug("Could not extract tree sha: %s/%s (branch=%s)", owner, repo, branch)
        return None


def fetch_repo_tree_paths(owner: str, repo: str, tree_sha: str) -> List[str]:
    s = _github_session()
    url = f"{GITHUB_API}/repos/{owner}/{repo}/git/trees/{tree_sha}"
    resp = _request_with_retries(s, "GET", url, params={"recursive": 1})

    if resp.status_code in (403, 404):
        LOG.debug("Tree unavailable: %s/%s (sha=%s, status=%d)", owner, repo, tree_sha, resp.status_code)
        return []

    resp.raise_for_status()
    data = resp.json() or {}
    tree = data.get("tree", []) or []
    paths = [t.get("path", "") for t in tree if t.get("type") == "blob" and t.get("path")]
    return [p for p in paths if isinstance(p, str) and p]


@lru_cache(maxsize=4096)
def fetch_text_file(owner: str, repo: str, path: str, ref: str, *, max_bytes: int = 250_000) -> str:
    """
    Fetch a text file from GitHub repo contents API. Returns "" if missing/forbidden/too big.
    Cached in-memory to reduce repeated API calls.
    """
    s = _github_session()
    url = f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}"
    resp = _request_with_retries(s, "GET", url, params={"ref": ref})

    if resp.status_code in (403, 404):
        LOG.debug("File unavailable: %s/%s:%s (ref=%s, status=%d)", owner, repo, path, ref, resp.status_code)
        return ""

    resp.raise_for_status()
    payload = resp.json() or {}

    size = payload.get("size")
    if isinstance(size, int) and size > max_bytes:
        LOG.debug("Skipping large file (%d bytes): %s/%s:%s", size, owner, repo, path)
        return ""

    content_b64 = payload.get("content")
    if isinstance(content_b64, str) and content_b64:
        try:
            return base64.b64decode(content_b64).decode("utf-8", errors="replace")
        except Exception:
            return ""

    download_url = payload.get("download_url")
    if isinstance(download_url, str) and download_url:
        raw = _request_with_retries(s, "GET", download_url, timeout=30)
        if raw.status_code == 200 and len(raw.content) <= max_bytes:
            return raw.text

    return ""


# -----------------------------
# Evidence extraction
# -----------------------------
MANIFEST_BASENAMES = {
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "pipfile",
    "environment.yml",
    "environment.yaml",
    "setup.py",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "makefile",
    "cmakelists.txt",
    "go.mod",
    "cargo.toml",
    "composer.json",
    "gemfile",
}

CI_HINT_PREFIXES = (".github/workflows/",)

IMPORT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("Flask", re.compile(r"\bfrom\s+flask\b|\bimport\s+flask\b", re.IGNORECASE)),
    ("FastAPI", re.compile(r"\bfrom\s+fastapi\b|\bimport\s+fastapi\b", re.IGNORECASE)),
    ("Django", re.compile(r"\bdjango\b", re.IGNORECASE)),
    ("Streamlit", re.compile(r"\bstreamlit\b", re.IGNORECASE)),
    ("LangChain", re.compile(r"\blangchain\b", re.IGNORECASE)),
    ("LlamaIndex", re.compile(r"\bllama_index\b|\bllamaindex\b", re.IGNORECASE)),
    ("TensorFlow", re.compile(r"\btensorflow\b", re.IGNORECASE)),
    ("PyTorch", re.compile(r"\btorch\b", re.IGNORECASE)),
    ("scikit-learn", re.compile(r"\bsklearn\b|\bscikit-learn\b", re.IGNORECASE)),
    ("OpenCV", re.compile(r"\bcv2\b|\bopencv\b", re.IGNORECASE)),
    ("React", re.compile(r"\bfrom\s+['\"]react['\"]|\brequire\(['\"]react['\"]\)", re.IGNORECASE)),
    # NOTE: "next" is a common word; keep this lightweight and accept occasional false positives.
    ("Next.js", re.compile(r"\bnext\b", re.IGNORECASE)),
    ("Vite", re.compile(r"\bvite\b", re.IGNORECASE)),
    ("Express", re.compile(r"\bexpress\b", re.IGNORECASE)),
]


def _clean_readme_excerpt(md: str, *, max_chars: int = 3500) -> str:
    if not md.strip():
        return ""
    text = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    lines: List[str] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("![") or ln.startswith("<img"):
            continue
        lines.append(ln)
    out = "\n".join(lines).strip()
    return out[:max_chars]


def _add_evidence(evd: Dict[str, List[str]], item: str, source: str) -> None:
    evd.setdefault(item, [])
    if source not in evd[item]:
        evd[item].append(source)


def extract_stack_from_package_json(text: str) -> List[str]:
    try:
        data = json.loads(text)
    except Exception:
        return []

    deps: List[str] = []
    for key in ("dependencies", "devDependencies", "peerDependencies"):
        block = data.get(key)
        if isinstance(block, dict):
            deps.extend(block.keys())

    mapped: List[str] = []
    dep_set = {d.lower() for d in deps}

    if "react" in dep_set:
        mapped.append("React")
    if "next" in dep_set:
        mapped.append("Next.js")
    if "vite" in dep_set:
        mapped.append("Vite")
    if "express" in dep_set:
        mapped.append("Express")
    if "typescript" in dep_set:
        mapped.append("TypeScript")
    if "tailwindcss" in dep_set:
        mapped.append("Tailwind CSS")
    if "prisma" in dep_set:
        mapped.append("Prisma")
    if "mongoose" in dep_set:
        mapped.append("MongoDB (Mongoose)")
    if "axios" in dep_set:
        mapped.append("Axios")

    keep: List[str] = []
    for candidate in ("langchain", "@google/genai", "firebase", "supabase", "openai"):
        if candidate in dep_set:
            keep.append(candidate)

    return mapped + keep


def extract_stack_from_requirements(text: str) -> List[str]:
    pkgs: List[str] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ln = re.split(r"[;<=>~! ]", ln, maxsplit=1)[0].strip()
        if ln:
            pkgs.append(ln.lower())

    mapped: List[str] = []
    pset = set(pkgs)

    if "flask" in pset:
        mapped.append("Flask")
    if "fastapi" in pset:
        mapped.append("FastAPI")
    if "django" in pset:
        mapped.append("Django")
    if "langchain" in pset:
        mapped.append("LangChain")
    if "llama-index" in pset or "llamaindex" in pset:
        mapped.append("LlamaIndex")
    if "torch" in pset:
        mapped.append("PyTorch")
    if "tensorflow" in pset:
        mapped.append("TensorFlow")
    if "scikit-learn" in pset:
        mapped.append("scikit-learn")
    if "opencv-python" in pset:
        mapped.append("OpenCV")
    if "numpy" in pset:
        mapped.append("NumPy")
    if "pandas" in pset:
        mapped.append("pandas")
    if "requests" in pset:
        mapped.append("Requests")

    return mapped


def extract_stack_from_pom_xml(text: str) -> List[str]:
    lowered = text.lower()
    mapped: List[str] = []
    if "spring-boot" in lowered:
        mapped.append("Spring Boot")
    if "<artifactid>junit" in lowered:
        mapped.append("JUnit")
    if "<artifactid>maven" in lowered or "<plugin>" in lowered:
        mapped.append("Maven")
    return mapped


def extract_stack_from_gradle(text: str) -> List[str]:
    lowered = text.lower()
    mapped: List[str] = ["Gradle"]
    if "spring-boot" in lowered:
        mapped.append("Spring Boot")
    if "kotlin" in lowered:
        mapped.append("Kotlin")
    return mapped


def detect_stack_from_text_search(text: str) -> List[str]:
    found: List[str] = []
    for name, pattern in IMPORT_PATTERNS:
        if pattern.search(text):
            found.append(name)
    return found


def choose_key_files(all_paths: Sequence[str]) -> List[str]:
    chosen: List[str] = []
    for p in all_paths:
        base = p.split("/")[-1].lower()
        if base in MANIFEST_BASENAMES:
            chosen.append(p)
        elif p.lower().startswith(CI_HINT_PREFIXES):
            if p.lower().endswith((".yml", ".yaml")):
                chosen.append(p)
        elif base.endswith(".json") and ("n8n" in p.lower() or "workflow" in p.lower()):
            chosen.append(p)

    chosen.sort(key=lambda x: (x.count("/"), x.lower()))
    return chosen[:40]


def choose_source_files_for_scan(all_paths: Sequence[str], *, max_files: int = 20) -> List[str]:
    exts = (".py", ".js", ".ts", ".tsx", ".jsx", ".java")
    candidates = [p for p in all_paths if p.lower().endswith(exts)]
    candidates.sort(key=lambda x: (x.count("/"), x.lower()))
    return candidates[:max_files]


def build_repo_evidence(owner: str, repo: Repo) -> RepoEvidence:
    t0 = time.perf_counter()
    LOG.info("Building evidence: %s", repo.full_name or f"{owner}/{repo.name}")

    languages = fetch_repo_languages(owner, repo.name)
    LOG.debug("Languages: %s (%d)", repo.name, len(languages))

    readme_md = fetch_readme_markdown(owner, repo.name, repo.default_branch)
    readme_excerpt = _clean_readme_excerpt(readme_md)
    if readme_excerpt:
        LOG.debug("README excerpt length: %s (%d chars)", repo.name, len(readme_excerpt))
    else:
        LOG.debug("No README excerpt: %s", repo.name)

    tree_sha = fetch_branch_tree_sha(owner, repo.name, repo.default_branch)
    paths = fetch_repo_tree_paths(owner, repo.name, tree_sha) if tree_sha else []
    LOG.debug("Repo paths discovered: %s (%d)", repo.name, len(paths))

    key_files = choose_key_files(paths)
    source_files = choose_source_files_for_scan(paths)

    LOG.debug("Key files selected: %s (%d)", repo.name, len(key_files))
    LOG.debug("Source files selected: %s (%d)", repo.name, len(source_files))

    detected: List[str] = []
    evidence_map: Dict[str, List[str]] = {}
    used_files: List[str] = []

    # Base language signals
    if repo.language:
        detected.append(repo.language)
        _add_evidence(evidence_map, repo.language, "GitHub (primary language)")

    for lang in sorted(languages.keys()):
        _add_evidence(evidence_map, lang, "GitHub (languages)")
    for lang in sorted(languages.keys()):
        if lang not in detected:
            detected.append(lang)

    # README signals
    if readme_excerpt:
        for item in detect_stack_from_text_search(readme_excerpt):
            if item not in detected:
                detected.append(item)
            _add_evidence(evidence_map, item, "README")

        if re.search(r"\bgemini\b|\bgoogle ai\b|\bgenai\b", readme_excerpt, re.IGNORECASE):
            if "Google Gemini API" not in detected:
                detected.append("Google Gemini API")
            _add_evidence(evidence_map, "Google Gemini API", "README")

        if re.search(r"\bn8n\b", readme_excerpt, re.IGNORECASE):
            if "n8n" not in detected:
                detected.append("n8n")
            _add_evidence(evidence_map, "n8n", "README")

    # Parse key files
    for path in key_files:
        txt = fetch_text_file(owner, repo.name, path, repo.default_branch)
        if not txt:
            continue
        used_files.append(path)

        base = path.split("/")[-1].lower()
        extracted: List[str] = []

        if base == "package.json":
            extracted = extract_stack_from_package_json(txt)
        elif base == "requirements.txt":
            extracted = extract_stack_from_requirements(txt)
        elif base == "pom.xml":
            extracted = extract_stack_from_pom_xml(txt)
        elif base in ("build.gradle", "build.gradle.kts"):
            extracted = extract_stack_from_gradle(txt)
        elif base in ("dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
            extracted = ["Docker"]
        elif path.lower().startswith(".github/workflows/") and base.endswith((".yml", ".yaml")):
            extracted = ["GitHub Actions"]
        elif base in ("pyproject.toml", "pipfile", "setup.py"):
            extracted = detect_stack_from_text_search(txt)
        elif base.endswith(".json") and ("n8n" in path.lower() or "workflow" in path.lower()):
            extracted = (
                ["n8n"]
                + (["LangChain"] if "langchain" in txt.lower() else [])
                + (["Google Gemini API"] if ("gemini" in txt.lower() or "genai" in txt.lower()) else [])
            )

        for item in extracted:
            if item not in detected:
                detected.append(item)
            _add_evidence(evidence_map, item, path)

    # Lightweight scan of a few source files
    for path in source_files:
        txt = fetch_text_file(owner, repo.name, path, repo.default_branch, max_bytes=80_000)
        if not txt:
            continue
        used_files.append(path)

        for item in detect_stack_from_text_search(txt):
            if item not in detected:
                detected.append(item)
            _add_evidence(evidence_map, item, path)

        if "gemini" in txt.lower() or "genai" in txt.lower():
            if "Google Gemini API" not in detected:
                detected.append("Google Gemini API")
            _add_evidence(evidence_map, "Google Gemini API", path)

        if "langchain" in txt.lower():
            if "LangChain" not in detected:
                detected.append("LangChain")
            _add_evidence(evidence_map, "LangChain", path)

    # De-dupe while preserving order
    seen = set()
    detected_clean: List[str] = []
    for x in detected:
        if x and x not in seen:
            detected_clean.append(x)
            seen.add(x)

    ev = RepoEvidence(
        repo=repo,
        languages=languages,
        readme_excerpt=readme_excerpt,
        detected_stack=detected_clean,
        stack_evidence=evidence_map,
        key_files_used=sorted(set(used_files)),
    )

    LOG.info(
        "Evidence done: %s | stack=%d items | files=%d | %.2fs",
        repo.name,
        len(ev.detected_stack),
        len(ev.key_files_used),
        time.perf_counter() - t0,
    )
    LOG.debug("Detected stack (%s): %s", repo.name, ev.detected_stack)
    return ev


# -----------------------------
# Gemini generation
# -----------------------------
RESPONSE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["repo", "goal", "description", "tech_stack"],
        "additionalProperties": False,
        "properties": {
            "repo": {"type": "string", "description": "Repository name, exactly matching input repo name."},
            "goal": {"type": "string", "description": "1 sentence describing the project goal."},
            "description": {
                "type": "string",
                "description": "2-3 sentences explaining how the project achieves the goal, based ONLY on evidence.",
            },
            "tech_stack": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of technologies actually evidenced in README / dependency files / code scan.",
            },
        },
    },
}


@lru_cache(maxsize=1)
def _gemini_client() -> genai.Client:
    # SDK picks up GEMINI_API_KEY / GOOGLE_API_KEY from env
    return genai.Client()


def gemini_generate_batch(
    client: genai.Client,
    *,
    model: str,
    batch: List[RepoEvidence],
) -> List[Dict[str, Any]]:
    """
    Returns list of {repo, goal, description, tech_stack} dicts.
    """
    t0 = time.perf_counter()
    LOG.info("Gemini generate: model=%s | batch=%d repos", model, len(batch))

    payload: List[Dict[str, Any]] = []
    for ev in batch:
        repo = ev.repo
        payload.append(
            {
                "repo": repo.name,
                "github_description": repo.description,
                "archived": repo.archived,
                "fork": repo.fork,
                "primary_language": repo.language,
                "languages_breakdown": ev.languages,
                "readme_excerpt": ev.readme_excerpt,
                "allowed_tech_stack": ev.detected_stack,
                "tech_stack_evidence": ev.stack_evidence,
                "files_scanned": ev.key_files_used,
            }
        )

    system_rules = """
You are generating RESUME-READY project summaries.

Hard rules (must follow):
- Use ONLY the provided evidence (README excerpt, dependency/manifest signals, code scan signals, languages, GitHub description).
- Do NOT invent metrics, users, downloads, performance numbers, awards, or real-world adoption unless explicitly in evidence.
- Keep it impressive by using strong verbs and clear architecture phrasing, but remain strictly factual.
- Tech stack MUST be a subset of allowed_tech_stack (you may drop uncertain items; do not add new ones).
- If evidence is thin, be transparent in wording (e.g., "Prototype" / "Initial implementation") rather than guessing.

Output must match the JSON schema exactly.
""".strip()

    prompt = (
        system_rules
        + "\n\nHere are the repositories and evidence as JSON:\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    try:
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config={
                "temperature": 0.2,
                "response_mime_type": "application/json",
                "response_json_schema": RESPONSE_JSON_SCHEMA,
            },
        )
    except Exception as exc:
        LOG.exception("Gemini call failed: %s", exc)
        raise

    try:
        data = json.loads(resp.text)
        if isinstance(data, list):
            LOG.info("Gemini done: %d items | %.2fs", len(data), time.perf_counter() - t0)
            return data
    except Exception as exc:
        LOG.error("Gemini returned non-JSON or invalid JSON: %s", exc)
        LOG.debug("Gemini raw response text (truncated): %s", (resp.text or "")[:2000])

    raise RuntimeError("Gemini returned an invalid JSON response (unexpected).")


def sanitize_tech_stack(model_stack: Sequence[str], allowed: Sequence[str]) -> List[str]:
    allowed_set = {a.strip().lower(): a for a in allowed if a and a.strip()}
    out: List[str] = []
    seen = set()

    for item in model_stack:
        if not isinstance(item, str):
            continue
        key = item.strip().lower()
        if not key:
            continue
        if key in allowed_set and key not in seen:
            out.append(allowed_set[key])
            seen.add(key)

    return out


# -----------------------------
# Output formatting + cache
# -----------------------------
def load_cache(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_cache(path: str, cache: Dict[str, Any]) -> None:
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def format_repo_block(repo_name: str, goal: str, description: str, tech_stack: Sequence[str]) -> str:
    tech_line = ", ".join(tech_stack) if tech_stack else "Not specified (insufficient evidence in repo files)."
    return "\n".join(
        [
            f"{repo_name} :",
            f"- Goal : {goal.strip()}",
            f"- Description : {description.strip()}",
            f"- Tech stack : {tech_line}",
            "",
        ]
    )


# -----------------------------
# Main
# -----------------------------
def chunked(seq: Sequence[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("username", help="GitHub username/org, e.g. GalexyBrain")
    ap.add_argument("--model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--skip-forks", action="store_true")
    ap.add_argument("--cache", default=".repo_kb_cache.json")
    ap.add_argument("--force", action="store_true", help="Ignore cache and regenerate")

    # Logging flags
    ap.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"), help="DEBUG, INFO, WARNING, ERROR")
    ap.add_argument("--log-file", default=os.getenv("LOG_FILE", ""), help="Optional log file path")

    # GitHub throttle
    ap.add_argument(
        "--github-min-interval-ms",
        type=int,
        default=int(os.getenv("GITHUB_MIN_INTERVAL_MS", "0")),
        help="Minimum delay between GitHub requests (helps avoid secondary rate limits). Example: 250",
    )

    args = ap.parse_args(argv[1:])
    setup_logging(level=args.log_level, log_file=(args.log_file or None))
    set_github_throttle(args.github_min_interval_ms)

    t0 = time.perf_counter()
    LOG.info(
        "Starting run | user=%s | model=%s | batch_size=%d | github_min_interval_ms=%d",
        args.username,
        args.model,
        args.batch_size,
        args.github_min_interval_ms,
    )

    repos = list_repos(args.username, skip_forks=args.skip_forks)

    cache = load_cache(args.cache)
    cache.setdefault("version", 1)
    cache.setdefault("items", {})  # repo_name -> {goal, description, tech_stack}

    cached_count = 0
    if not args.force:
        cached_count = sum(1 for r in repos if r.name in cache["items"])
    LOG.info("Cache: path=%s | force=%s | cached_hits=%d", args.cache, args.force, cached_count)

    client = _gemini_client()

    to_process: List[RepoEvidence] = []
    for idx, r in enumerate(repos, start=1):
        if not args.force and r.name in cache["items"]:
            LOG.debug("Cache hit (%d/%d): %s", idx, len(repos), r.name)
            continue
        LOG.info("Queueing (%d/%d): %s", idx, len(repos), r.name)
        to_process.append(build_repo_evidence(args.username, r))

    if to_process:
        LOG.info("Generating summaries for %d repos (uncached)", len(to_process))
        for bidx, batch in enumerate(chunked(to_process, max(1, args.batch_size)), start=1):
            LOG.info("Batch %d: %d repos", bidx, len(batch))
            results = gemini_generate_batch(client, model=args.model, batch=batch)

            by_repo = {x.get("repo"): x for x in results if isinstance(x, dict)}

            for ev in batch:
                rname = ev.repo.name
                item = by_repo.get(rname)
                if not item:
                    LOG.warning("Gemini omitted repo in output; using fallback: %s", rname)
                    cache["items"][rname] = {
                        "goal": "Project goal not clearly stated in available evidence.",
                        "description": ev.repo.description
                        or "Insufficient README/dependency evidence to generate a detailed description.",
                        "tech_stack": ev.detected_stack,
                    }
                    continue

                model_stack = item.get("tech_stack", [])
                safe_stack = sanitize_tech_stack(
                    model_stack if isinstance(model_stack, list) else [],
                    ev.detected_stack,
                )

                cache["items"][rname] = {
                    "goal": str(item.get("goal", "")).strip(),
                    "description": str(item.get("description", "")).strip(),
                    "tech_stack": safe_stack,
                }

                LOG.debug("Saved: %s | stack=%d (allowed=%d)", rname, len(safe_stack), len(ev.detected_stack))

            save_cache(args.cache, cache)
            LOG.info("Cache saved after batch %d -> %s", bidx, args.cache)
    else:
        LOG.info("Nothing to process (all repos served from cache).")

    LOG.info("Printing final report for %d repos", len(repos))
    for r in repos:
        item = cache["items"].get(r.name)
        if not item:
            print(
                format_repo_block(
                    r.name,
                    "Project goal not clearly stated in available evidence.",
                    r.description or "Insufficient evidence available.",
                    [x for x in [r.language] if x],
                ),
                end="",
            )
            continue

        print(
            format_repo_block(
                r.name,
                item.get("goal", "") or "Project goal not clearly stated in available evidence.",
                item.get("description", "") or (r.description or "Insufficient evidence available."),
                item.get("tech_stack", []) or [],
            ),
            end="",
        )

    LOG.info("Done | total_repos=%d | elapsed=%.2fs", len(repos), time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
