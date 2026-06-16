"""Shared model-client configuration for every demo in this repo.

AutoGen's agents don't talk to a provider directly — they take a *model client*.
We build one here, once, and reuse it across all the demos so the framework
code in each example stays about the *pattern*, not the plumbing.

By default we run against **OpenAI** directly. Export your key before running
any demo:

    export OPENAI_API_KEY=<your-openai-key>

The default model is ``gpt-4o-mini`` — a fast, inexpensive model that supports
native tool-calling (which examples 02-04 rely on). Override it with
``OPENAI_MODEL`` without touching demo code:

    OPENAI_MODEL=gpt-4o

Prefer a local model instead? Set ``LLM_PROVIDER=ollama`` to fall back to a
local Ollama server (no key, no network):

    LLM_PROVIDER=ollama
    OLLAMA_MODEL=llama3.2                 # default
    OLLAMA_BASE_URL=http://localhost:11434
"""

import os

from autogen_core.models import ModelFamily, ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

# Load a repo-root .env (if present) so OPENAI_API_KEY etc. don't have to be
# exported in the shell. Real environment variables still take precedence.
load_dotenv()

# ── OpenAI (default) ─────────────────────────────────────────────────────────
# A small, capable, tool-calling model. AutoGen infers its capabilities from
# the model name, so no model_info is needed for OpenAI's own models.
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

# ── Ollama (opt-in fallback) ─────────────────────────────────────────────────
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


# Ollama serves non-OpenAI models, so AutoGen can't infer their capabilities
# from the model name. We declare them explicitly. The important flag for this
# course is `function_calling=True` — examples 02-04 delegate, select speakers,
# and call tools, all of which need it.
def _model_info(family: str = ModelFamily.UNKNOWN) -> ModelInfo:
    return ModelInfo(
        vision=False,
        function_calling=True,
        json_output=True,
        family=family,
        structured_output=True,
    )


def get_model_client() -> OpenAIChatCompletionClient:
    """Return the shared model client — OpenAI by default, local Ollama if opted in.

    Every demo calls this and passes the result to its agents as `model_client`.
    Swapping the whole repo to a different model is a one-line env-var change.
    """
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()

    if provider == "ollama":
        model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        return OpenAIChatCompletionClient(
            model=model,
            # Ollama exposes an OpenAI-compatible API under /v1.
            base_url=f"{base_url}/v1",
            api_key="ollama",  # placeholder — Ollama ignores it
            model_info=_model_info(),
            temperature=0.6,
        )

    # OpenAI — AutoGen infers vision/function-calling/etc. from the model name,
    # so no base_url or model_info is required.
    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY must be set. Export it:\n"
            "    export OPENAI_API_KEY=<your-openai-key>\n"
            "Or set LLM_PROVIDER=ollama to use a local model instead."
        )
    return OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        # A little randomness keeps generated text from feeling robotic, but
        # stays low enough that demo output is reproducible-ish.
        temperature=0.6,
    )
