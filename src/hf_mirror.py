from __future__ import annotations

import os


DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
PROXY_ENV_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def setup_hf_endpoint() -> str:
    """Use a China-friendly HuggingFace mirror unless the user already configured one.

    By default, proxy variables are removed so stale WSL/Windows proxy settings do not
    override the mirror endpoint. Set USE_SYSTEM_PROXY=1 if a proxy is really needed.
    """
    endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")
    os.environ["HF_ENDPOINT"] = endpoint
    if os.environ.get("USE_SYSTEM_PROXY") != "1":
        for name in PROXY_ENV_NAMES:
            os.environ.pop(name, None)
    return endpoint
