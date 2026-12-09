"""Settings for the travel assistant.

Everything here can be overridden with an environment variable so the same
code runs locally, in notebooks, and in containers.
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# The travel-assistant folder. Notebooks change to it so relative paths work.
ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
_ENV_MTIME_NS: int | None = None


def _sync_env() -> None:
    """Load or reload ROOT/.env whenever the file changes on disk."""
    global _ENV_MTIME_NS
    if not ENV_PATH.is_file():
        return
    mtime_ns = ENV_PATH.stat().st_mtime_ns
    if mtime_ns != _ENV_MTIME_NS:
        load_dotenv(ENV_PATH, override=True)
        _ENV_MTIME_NS = mtime_ns


_sync_env()

# "Today" is fixed so date checks give the same result no matter when you run them.
# 2027-01-19 is a Tuesday, so "this Friday" (Jan 22) and "next Friday" (Jan 29) are clearly different.
TODAY = date.fromisoformat(os.getenv("TRAVEL_TODAY", "2027-01-19"))

# Path to the SQLite file that holds flights, hotels, and reservations.
DB_PATH = os.getenv("TRAVEL_DB_PATH", "travel.db")

# The traveler the assistant is helping. Tools only read and write this user's bookings.
USER_ID = os.getenv("TRAVEL_USER_ID", "user_001")

VENDOR_ALIASES = {
    "openrouter": "openrouter",
    "gemini": "google_genai",
    "google": "google_genai",
    "google_genai": "google_genai",
    "google-genai": "google_genai",
    "openai": "openai",
}

VENDOR_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "google_genai": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
}

DEFAULT_MODELS = {
    "openrouter": "google/gemini-2.5-flash-lite",
    "google_genai": "gemini-3.8-flash",
    "openai": "gpt-5.5",
}


def _env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _get_api_key(vendor: str) -> str | None:
    for env_var in VENDOR_KEY_ENV_VARS[vendor]:
        key = _env(env_var)
        if key:
            return key
    return None


def _normalize_vendor(raw_vendor: str) -> str:
    vendor = VENDOR_ALIASES.get(raw_vendor.strip().lower())
    if vendor is None:
        supported = ", ".join(sorted(DEFAULT_MODELS))
        raise ValueError(
            f"Unsupported TRAVEL_VENDOR={raw_vendor!r}. Expected one of: {supported} (or 'gemini')."
        )
    return vendor


def _split_model_spec(raw_model: str) -> tuple[str | None, str]:
    if ":" in raw_model:
        prefix, rest = raw_model.split(":", 1)
        if prefix.strip().lower() in VENDOR_ALIASES:
            return VENDOR_ALIASES[prefix.strip().lower()], rest.strip()
    return None, raw_model.strip()


def _infer_vendor_from_model(model_name: str) -> str | None:
    lower = model_name.lower()
    if "/" in model_name and not lower.startswith("models/") and _get_api_key("openrouter"):
        return "openrouter"
    if lower.startswith(("gemini", "models/gemini")) and _get_api_key("google_genai"):
        return "google_genai"
    if lower.startswith(("gpt-", "o1", "o3", "o4")) and _get_api_key("openai"):
        return "openai"
    return None


def _validate_model_for_vendor(vendor: str, model_name: str) -> None:
    lower = model_name.lower()
    if vendor == "google_genai":
        if ("/" in model_name and not lower.startswith("models/")) or lower.startswith(
            ("gpt-", "o1", "o3", "o4", "claude-")
        ):
            raise ValueError(
                f"Model {model_name!r} is not a Gemini model, but vendor 'google_genai' is active. "
                "Set TRAVEL_MODEL to a Gemini model (e.g. 'gemini-3.8-flash') or unset TRAVEL_MODEL."
            )
    elif vendor == "openai":
        if "/" in model_name or lower.startswith(("gemini", "claude-")):
            raise ValueError(
                f"Model {model_name!r} is not an OpenAI model, but vendor 'openai' is active. "
                "Set TRAVEL_MODEL to an OpenAI model (e.g. 'gpt-5.5') or unset TRAVEL_MODEL."
            )


def get_model_config() -> tuple[str, str, str]:
    """Resolve (vendor, model_name, api_key) from environment variables.

    Supports OpenRouter (OPENROUTER_API_KEY), Gemini (GEMINI_API_KEY / GOOGLE_API_KEY),
    and OpenAI (OPENAI_API_KEY). Whichever vendor is selected always uses that vendor's
    model unless overridden with a compatible TRAVEL_MODEL.
    """
    _sync_env()

    explicit_vendor_raw = _env("TRAVEL_VENDOR")
    explicit_vendor = _normalize_vendor(explicit_vendor_raw) if explicit_vendor_raw else None

    explicit_model_raw = _env("TRAVEL_MODEL")
    model_vendor, parsed_model = (
        _split_model_spec(explicit_model_raw) if explicit_model_raw else (None, None)
    )

    if explicit_vendor and model_vendor and explicit_vendor != model_vendor:
        raise ValueError(
            f"TRAVEL_VENDOR={explicit_vendor_raw!r} conflicts with TRAVEL_MODEL={explicit_model_raw!r}."
        )

    vendor = explicit_vendor or model_vendor
    if vendor is None:
        if parsed_model:
            vendor = _infer_vendor_from_model(parsed_model)
        if vendor is None:
            for candidate in ("openrouter", "google_genai", "openai"):
                if _get_api_key(candidate):
                    vendor = candidate
                    break

    if vendor is None:
        raise ValueError(
            "No LLM API key is set. Set OPENROUTER_API_KEY or GEMINI_API_KEY "
            "(or OPENAI_API_KEY) in your .env file."
        )

    api_key = _get_api_key(vendor)
    if not api_key:
        expected_keys = " or ".join(VENDOR_KEY_ENV_VARS[vendor])
        raise ValueError(
            f"Vendor {vendor!r} is configured, but {expected_keys} is not set."
        )

    model_name = parsed_model or DEFAULT_MODELS[vendor]
    _validate_model_for_vendor(vendor, model_name)
    return vendor, model_name, api_key


def init_model(**kwargs):
    """Instantiate the configured vendor's LangChain chat model."""
    vendor, model_name, api_key = get_model_config()

    if vendor == "openrouter":
        try:
            return init_chat_model(
                model_name,
                model_provider="openrouter",
                api_key=api_key,
                **kwargs,
            )
        except ImportError:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                **kwargs,
            )

    if vendor == "google_genai":
        return init_chat_model(
            model_name,
            model_provider="google_genai",
            api_key=api_key,
            **kwargs,
        )

    return init_chat_model(
        model_name,
        model_provider="openai",
        api_key=api_key,
        **kwargs,
    )


def __getattr__(name: str):
    if name == "VENDOR":
        try:
            return get_model_config()[0]
        except ValueError:
            return None
    if name == "MODEL":
        try:
            vendor, model_name, _ = get_model_config()
            return f"{vendor}:{model_name}"
        except ValueError:
            return None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
