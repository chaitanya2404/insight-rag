"""Layered configuration: dataclass defaults < YAML < environment < CLI flags.

Secrets are environment-only. `anthropic_api_key` is never a YAML key and never
a CLI flag (that would leak into shell history); it is read from the process
environment at the moment a client is built, and never stored on this object.
"""

from __future__ import annotations

import os
import types
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from .errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PREFIX = "INSIGHT_RAG_"


@dataclass
class CorpusConfig:
    raw_dir: str = "data/raw"
    tickers: tuple[str, ...] = ("AAPL", "MSFT", "JNJ", "WMT", "PG")
    years: int = 4
    user_agent: str = "insight-rag research project contact@example.com"
    rate_limit_per_sec: float = 5.0


@dataclass
class ChunkingConfig:
    # 256 is not a free parameter: it is the verified max_seq_length of
    # all-MiniLM-L6-v2. Anything larger is silently truncated at encode time
    # and the tail of every chunk becomes unretrievable.
    size_tokens: int = 256
    overlap_tokens: int = 51  # 20%
    min_section_tokens: int = 50  # drop stub sections (Item 4 is often 24 tokens)
    drop_items: tuple[str, ...] = ("15",)  # exhibit index: near-duplicate boilerplate


@dataclass
class EmbeddingConfig:
    provider: str = "sentence_transformer"  # or "fake" (deterministic, offline)
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    device: str = "auto"
    normalize: bool = True


@dataclass
class IndexConfig:
    dir: str = ".cache/index"


@dataclass
class RetrievalConfig:
    top_k: int = 5
    fetch_k: int = 25
    mmr_lambda: float = 0.6
    use_mmr: bool = False  # measured: MMR loses on this corpus, see README ablation
    min_score: float | None = None  # None = disabled; see README on portability


@dataclass
class GenerationConfig:
    model: str = "claude-opus-5"
    max_tokens: int = 2000
    effort: str = "low"  # low | medium | high | xhigh | max
    input_price_per_mtok: float = 5.0
    output_price_per_mtok: float = 25.0


@dataclass
class EvalConfig:
    gold_set: str = "evals/gold_set.json"
    results_dir: str = "evals/results"
    ks: tuple[int, ...] = (1, 3, 5, 10)
    bootstrap_samples: int = 1000


@dataclass
class Config:
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ #

    @property
    def raw_dir(self) -> Path:
        return _resolve(self.corpus.raw_dir)

    @property
    def index_dir(self) -> Path:
        return _resolve(self.index.dir)

    @staticmethod
    def generation_enabled() -> bool:
        """True when a credential is present in the environment.

        Read at call time, never cached, never stored on the config object.
        """
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def redacted(self) -> dict[str, Any]:
        """Config as printed by `doctor`. Secrets appear as set|MISSING only."""
        d = self.to_dict()
        d["anthropic_api_key"] = "set" if self.generation_enabled() else "MISSING"
        return d


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(
    yaml_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Build a Config from defaults < YAML < env < explicit overrides.

    Env vars use `INSIGHT_RAG_<SECTION>__<KEY>`, e.g.
    `INSIGHT_RAG_RETRIEVAL__TOP_K=8`.
    """
    cfg = Config()

    path = Path(yaml_path) if yaml_path else REPO_ROOT / "configs" / "default.yaml"
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path} must contain a YAML mapping")
        if "anthropic_api_key" in raw:
            raise ConfigError(
                "anthropic_api_key must never appear in a config file. "
                "Set the ANTHROPIC_API_KEY environment variable instead."
            )
        _apply(cfg, raw, source=str(path))

    _apply(cfg, _env_overrides(), source="environment")

    if overrides:
        _apply(cfg, overrides, source="cli")

    return cfg


def _env_overrides() -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for key, value in os.environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        body = key[len(ENV_PREFIX) :].lower()
        if "__" not in body:
            continue
        section, _, name = body.partition("__")
        out.setdefault(section, {})[name] = value
    return out


def _apply(cfg: Config, data: dict[str, Any], source: str) -> None:
    section_names = {f.name for f in fields(cfg)}
    for section, values in data.items():
        if section not in section_names:
            raise ConfigError(f"unknown config section '{section}' (from {source})")
        if not isinstance(values, dict):
            raise ConfigError(f"config section '{section}' must be a mapping (from {source})")
        target = getattr(cfg, section)
        valid = {f.name: f for f in fields(target)}
        annotations = get_type_hints(type(target))
        for key, value in values.items():
            if key not in valid:
                raise ConfigError(f"unknown key '{section}.{key}' (from {source})")
            try:
                coerced = _coerce(value, annotations[key])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"invalid value for '{section}.{key}' (from {source}): "
                    f"{value!r} is not a valid {annotations[key]} ({exc})"
                ) from exc
            setattr(target, key, coerced)


_TRUE = {"1", "true", "yes", "on"}
_NULL = {"", "none", "null"}


def _coerce(value: Any, annotation: Any) -> Any:
    """Coerce a value to a field's *declared* type.

    The declared type, never the current value's type: env vars are always
    strings, and a field whose default is `None` (`retrieval.min_score`) has no
    type to infer from, so inference silently leaves a `str` in a float field
    and the failure surfaces much later as a TypeError inside retrieval.
    """
    options = [o for o in _union_options(annotation) if o is not type(None)]
    optional = len(options) < len(_union_options(annotation))

    if not isinstance(value, str):
        if isinstance(value, list) and any(get_origin(o) is tuple for o in options):
            item = _tuple_item_type(next(o for o in options if get_origin(o) is tuple))
            return tuple(_coerce(v, item) for v in value)
        return value

    if optional and value.strip().lower() in _NULL:
        return None

    for opt in options:
        if opt is bool:
            return value.strip().lower() in _TRUE
        if opt is int:
            return int(value)
        if opt is float:
            return float(value)
        if get_origin(opt) is tuple:
            item = _tuple_item_type(opt)
            return tuple(_coerce(v.strip(), item) for v in value.split(",") if v.strip())
        if opt is str:
            return value
    return value


def _union_options(annotation: Any) -> tuple[Any, ...]:
    if get_origin(annotation) in (Union, types.UnionType):
        return get_args(annotation)
    return (annotation,)


def _tuple_item_type(annotation: Any) -> Any:
    args = [a for a in get_args(annotation) if a is not Ellipsis]
    return args[0] if args else str


assert is_dataclass(Config)
