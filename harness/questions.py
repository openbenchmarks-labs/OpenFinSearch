"""Loading questions. The dataset is not in this repo: it is read from Hugging Face, or from local files.

--data accepts:
  hf:<owner>/<name>[@<revision>]   a Hugging Face dataset repo with historical-lookup.jsonl,
                                    multi-hop-lookup.jsonl and live-lookup-stocks.jsonl at its root (the default)
  <directory>                       a local folder with the same files
  <file>.jsonl                      one file; each row needs id, question, answer, tolerance and one of
                                    `lookup` (historical | multi_hop), `task` (historical-lookup |
                                    multi-hop-lookup) or `search` (single | multi)

Live filings questions are read from live-lookup-filings.jsonl the same way (load_live_filings). Each live file
falls back to its earlier name (live-lookup.jsonl, live-filings.jsonl) when a dataset does not have the new one.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from . import config

TASK_FILES = {task: f"{task}.jsonl" for task in config.CONFIGS}
LIVE_FILE = "live-lookup-stocks.jsonl"
LIVE_FILINGS_FILE = "live-lookup-filings.jsonl"
# Earlier names, read when a dataset does not have the file above.
LIVE_FILE_OLD = "live-lookup.jsonl"
LIVE_FILINGS_FILE_OLD = "live-filings.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _hf_file(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    repo, _, revision = repo.partition("@")
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision or None))


def _live_path(kind: str, where: str, names: tuple[str, ...]) -> Path:
    """The first of `names` the dataset has: a Hugging Face repo or a local folder."""
    if kind == "hf":
        from huggingface_hub.utils import EntryNotFoundError

        for name in names[:-1]:
            try:
                return _hf_file(where, name)
            except EntryNotFoundError:
                continue
        return _hf_file(where, names[-1])
    found = [Path(where) / n for n in names if (Path(where) / n).exists()]
    return found[0] if found else Path(where) / names[0]


def _source(data: str) -> tuple[str, str]:
    data = data or f"hf:{config.dataset_repo()}"
    if data.startswith("hf:"):
        return "hf", data[3:]
    return "local", data


def _normalise(row: dict, task: str | None, source: str) -> dict:
    q = dict(row)
    q.setdefault("question", q.get("query"))
    if task:
        q["search"] = config.CONFIGS[task]
    elif q.get("lookup") in config.LOOKUPS:
        q["search"] = config.LOOKUPS[q["lookup"]]
    elif q.get("task") in config.CONFIGS:
        q["search"] = config.CONFIGS[q["task"]]
    if q.get("search") not in ("single", "multi"):
        raise ValueError(f"{source}: row {q.get('id')} has no search class (set `lookup`, `task` or `search`)")
    q["task"] = "historical-lookup" if q["search"] == "single" else "multi-hop-lookup"
    for k in ("id", "question", "answer"):
        if not q.get(k):
            raise ValueError(f"{source}: row {q.get('id')} is missing {k}")
    q.setdefault("tolerance", "")
    q.setdefault("area", "")
    return q


def load_questions(data: str = "", tasks: tuple[str, ...] = tuple(config.CONFIGS)) -> list[dict]:
    kind, where = _source(data)
    out: list[dict] = []
    if kind == "local" and Path(where).is_file():
        out = [_normalise(r, None, where) for r in _read_jsonl(Path(where))]
        out = [q for q in out if q["task"] in tasks]
    else:
        for task in tasks:
            path = _hf_file(where, TASK_FILES[task]) if kind == "hf" else Path(where) / TASK_FILES[task]
            out += [_normalise(r, task, str(path)) for r in _read_jsonl(path)]
    ids = [q["id"] for q in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in the dataset")
    return out


def load_live_items(data: str = "") -> list[dict]:
    """Live lookup items: id, asset (equity), name, ticker, query_template."""
    kind, where = _source(data)
    if kind == "local" and Path(where).is_file():
        path = Path(where)
    else:
        path = _live_path(kind, where, (LIVE_FILE, LIVE_FILE_OLD))
    rows = _read_jsonl(path)
    for r in rows:
        if r.get("asset") != "equity":
            raise ValueError(f"{path}: live item {r.get('id')} has asset {r.get('asset')!r}; expected equity")
        missing = [k for k in ("id", "name", "ticker", "query_template") if not r.get(k)]
        if missing:
            raise ValueError(f"{path}: live item {r.get('id')} is missing {', '.join(missing)}")
    return rows


def load_live_filings(data: str = "") -> list[dict]:
    """Live filings questions: id, question, answer, tolerance and filed_at (when the filing became public)."""
    kind, where = _source(data)
    if kind == "local" and Path(where).is_file():
        path = Path(where)
    else:
        path = _live_path(kind, where, (LIVE_FILINGS_FILE, LIVE_FILINGS_FILE_OLD))
    rows = _read_jsonl(path)
    for r in rows:
        missing = [k for k in ("id", "question", "answer", "filed_at") if not r.get(k)]
        if missing:
            raise ValueError(f"{path}: live filings question {r.get('id')} is missing {', '.join(missing)}")
        try:
            filed = datetime.fromisoformat(str(r["filed_at"]).replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{path}: live filings question {r.get('id')} has filed_at {r['filed_at']!r}; "
                             "expected an ISO 8601 time") from None
        if filed.tzinfo is None:
            raise ValueError(f"{path}: live filings question {r.get('id')} has filed_at without a time zone")
        r.setdefault("tolerance", "")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in the live filings file")
    return rows
