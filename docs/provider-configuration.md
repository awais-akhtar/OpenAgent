# Model Provider Configuration

This page lists the model providers the gateway (`openagent/model_gateway.py`) can use, the environment variables that configure them, and the offline fixtures used to test provider code. Mail and calendar providers are covered in [provider-certification.md](provider-certification.md).

## Providers in the gateway

Local providers need no credentials and send nothing off the machine:

| Id | Backend | Variables |
| --- | --- | --- |
| `ollama` | Ollama HTTP server | `OPENAGENT_OLLAMA_URL` (default `http://127.0.0.1:11434`), `OPENAGENT_OLLAMA_MODEL`, `OPENAGENT_OLLAMA_EMBED_MODEL`, `OPENAGENT_OLLAMA_THINK=false` to turn reasoning off |
| `llamacpp` | llama.cpp server | `OPENAGENT_LLAMACPP_URL` (default `http://127.0.0.1:8080`), `OPENAGENT_LLAMACPP_MODEL` |
| `openvino-direct`, `olmoe-direct`, `qwen3moe-direct`, `qwen35-dense-direct` | In-process CPU engines | Model files; see [advanced-rag-and-cpu-engine.md](advanced-rag-and-cpu-engine.md) |
| `local` | Built-in offline fallback | none |

External providers are available only when an API key is set. They declare in the gateway that prompts may leave the user's infrastructure.

| Id | Variables | Default base URL |
| --- | --- | --- |
| `openai-compatible` | `OPENAGENT_OPENAI_BASE_URL` (required), `OPENAGENT_OPENAI_API_KEY`, `OPENAGENT_OPENAI_MODEL` (default `gpt-4o-mini`), `OPENAGENT_OPENAI_EMBED_MODEL` (default `text-embedding-3-small`) | none |
| `deepseek`, `mistral`, `groq`, `together`, `openrouter`, `xai`, `fireworks`, `perplexity`, `qwen` | `OPENAGENT_<NAME>_API_KEY`, `_BASE_URL`, `_MODEL`, `_EMBED_MODEL` | each vendor's OpenAI-compatible endpoint |

For the named providers, `_EMBED_MODEL` has no default, and embedding fails with a configuration error until it is set. There is no Anthropic or Google model provider in the gateway; an Anthropic or Google model is reachable only through an OpenAI-compatible endpoint that serves it.

Routing and fallback are controlled by `OPENAGENT_MODEL_ROUTING` (default `local-first`) and `OPENAGENT_MODEL_FALLBACK` (default `local`). `OPENAGENT_MODEL_TIMEOUT_SECONDS` sets the per-request model timeout (default 35, limited to 5 to 900). When a model does not answer in time, chat returns the offline message instead; [production-readiness.md](production-readiness.md) measures how often.

## Test fixtures

`tests/fixtures/provider_fixtures.py` holds fixture classes for OpenAI, Anthropic, Google, voice and calendar providers. They exist to test provider code paths: credential checks, response shapes, auth refresh, error mapping and secret redaction. They never make a network request. Each reads `<NAME>_TEST_MODE` (default `mock`); any other value, including `sandbox` and `real`, makes `validate_credentials()` return false and `create_completion()` raise, which `test_provider_config_test_mode_variants_fail_closed_outside_mock` checks. The fixture variables (`OPENAI_API_KEY`, `ANTHROPIC_BASE_URL`, `VOICE_PROVIDER`, `CALENDAR_PROVIDER` and so on) are read only by the fixtures, not by the application.

Error scenarios are chosen with `<NAME>_TEST_ERROR` or `handle_error("timeout" | "auth" | "rate_limit" | "not_found")`. `redact_secrets()` masks keys down to their last four characters.

Run the tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.model_providers.test_external_providers -v
```

`tests` is a namespace package, so run from the root or the `tests.fixtures` import fails.

To add a fixture, subclass `ProviderFixture` and implement `get_config`, `validate_credentials`, `create_completion`, `handle_auth_refresh`, `handle_error` and `redact_secrets`, call `_require_mock_mode` before returning data, and register the class in `get_fixture`.

## Not covered

No test in the repository calls a live external model provider. Whether the external providers work against a live vendor endpoint is not verified here.
