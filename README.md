# llm-connector

Go library (`softwares.drimotta.dev/llm-connector`) for connecting to LLM HTTP APIs (`ollama`, `anthropic`, `gemini`, `openai-compat`), embedding endpoints, and external coding-agent CLIs (`agy`, `claude-code`, `codex`, `opencode`, or any custom CLI) from a parametrized YAML file—with fail-closed privacy enforcement and native, append-only call auditing and token metering.

## Features
- **Unified YAML configuration** (`config`) with recursive `include:` merging, cycle detection, XDG search paths, and legacy key aliases (`kind`/`type`, `default`/`default_provider`).
- **Fail-closed privacy** (`policy`): `local_only` defaults to `true` only for `ollama`, with loopback endpoint validation and explicit `AllowRemote` opt-in.
- **Native auditing & token metering** (`meter`): every API and CLI call (success or failure) emits a UUID v7 `CallEvent` with provider, model, duration, token counts (`InputTokens`, `OutputTokens`, `CachedInputTokens`, `TotalTokens`), and sanitized error status. Includes an append-only JSONL event logger (`JSONLAuditWriter` / `OpenAppendJSONL`) and thread-safe in-memory aggregator (`MemoryMeter`).
- **Chat providers** (`chat`): multi-turn `Chat` with tool calling, `JSONMode`/`JSONSchema`, `HealthCheck`, and single-turn `Complete` helper for Ollama, Anthropic, Gemini (API key via `x-goog-api-key` header), and OpenAI-compatible APIs.
- **Embedding providers** (`embed`): batched `Embed` with 6000-char clamping and `HealthCheck` for Ollama, Gemini, and OpenAI-compatible APIs.
- **Coding-agent CLI runner** (`agent`): `NewGeneric` template engine plus presets `NewAgy`, `NewClaudeCode`, `NewCodex`, and `NewOpenCode`, with `json`/`ndjson`/`text` output parsing and token usage extraction.
- **Unified factory** (`registry`): constructs privacy-checked, env-resolved, metered clients from a `config.ProvidersFile`.

## Quick Start

```go
cfg, err := config.Load("llm-providers.yml")
if err != nil {
    log.Fatal(err)
}

mem := meter.NewMemoryMeter()
audit, err := meter.OpenAppendJSONL("audit.jsonl")
if err != nil {
    log.Fatal(err)
}
defer audit.Close()

obs := meter.MultiObserver(mem, audit)

provider, err := registry.BuildChat(cfg, cfg.DefaultName(), registry.Options{
    Observer:    obs,
    AllowRemote: true,
})
if err != nil {
    log.Fatal(err)
}

resp, err := chat.Complete(ctx, provider, chat.PromptRequest{
    SystemPrompt: "You are concise.",
    UserPrompt:   "Say hi.",
})
// mem.Snapshot() holds global, per-provider, and per-model token totals.
```

## Development

```bash
go test -race ./...
go vet ./...
```

## License

GNU General Public License v3.0 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
