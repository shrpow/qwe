# qwe

Minimalist Go coding agent harness: one model, one tool (`bash`), an
append-only event log, and deterministic batched context masking.
Pure Go standard library, zero external dependencies.

## Usage

```sh
cat > config.json <<'EOF'
{
  "model": "anthropic/claude-sonnet-4",
  "endpoint": "https://openrouter.ai",
  "token": "OPENROUTER_API_KEY",
  "context_limit": 200000,
  "output_token_limit": 16384
}
EOF
qwe --config config.json "fix the failing tests"
# or: echo "task" | qwe
# resume: qwe -resume last "continue"
#         qwe -resume 0190aaaa "continue"   # full UUID or its prefix
```

Token resolution: if the `token` value names an existing non-empty
environment variable, its value is used; otherwise it is a literal token.

## How it works

- **Turn loop** (`internal/loop`): ReAct — one model call, then tool
  calls run sequentially. A reply without tool calls ends the task.
- **One tool**: `bash -lc`, process-group isolated (`Setpgid` +
  `killpg`), full output persisted to `.qwe/traces/<uuid7>.out`.
- **Sessions**: each run gets its own log `.qwe/sessions/<uuid7>.jsonl`
  (id printed at startup). `-resume last` continues the most recent
  session; `-resume <uuid-or-prefix>` resolves it (ambiguous or missing
  is an error); without the flag a fresh session starts. Append-only,
  fsynced, UUIDv7-ordered. Orphan tool calls (crash) get synthetic error
  results on startup.
- **Context assembly** (`internal/session.Project`): static system
  prefix (`.qwe/prompt.md`, then `./AGENTS.md` right after), projected
  history, dynamic tail (status line). Byte-stable serialization.
- **Batched masking**: large successful tool outputs older than
  `keep_recent_tokens` OR `keep_recent_turns` are replaced by an
  offload marker every `mask_batch_turns` turns. Between batches the
  prefix is byte-identical → automatic KV-cache hits.
- **Failures are data**: command failures and model errors become
  events/messages, never crashes.

## Config

| key | default | meaning |
|---|---|---|
| `model`, `endpoint` | required | chat-completions target |
| `token` | required | env var name or literal |
| `context_limit` | required | input window (status line) |
| `output_token_limit` | required | `max_tokens` |
| `keep_recent_tokens` | 24000 | unmasked window (tokens) |
| `keep_recent_turns` | 12 | unmasked window (turns) |
| `mask_batch_turns` | 10 | masking cadence |
| `inline_output_max_bytes` | 2048 | masking threshold: bodies larger than this collapse to offload markers once outside the recent window |
| `full_output_max_bytes` | 16384 | fresh outputs are stored (and shown) in full up to this size; larger ones get a bounded head+tail view |
| `reasoning_effort` | medium | one of none\|minimal\|low\|medium\|high; set `""` to omit the field from requests |
| `command_timeout_sec` | 120 | bash timeout |
| `max_retries` | 3 | full-attempt retries of a failed model call |
| `retry_timeout_ms` | 2000 | sleep between retry attempts |

## `.qwe/` layout

```
.qwe/config.json   written by the user (see Config)
.qwe/prompt.md     harness contract + environment rules (bootstrapped, editable)
.qwe/sessions/     one append-only event log per run, v:1 schema
.qwe/traces/       full command outputs, flat <uuid7>.out files
```

`./AGENTS.md` in the working directory (optional) is appended to the
system prompt right after `.qwe/prompt.md`.

## Layout

```
cmd/qwe/          entrypoint + DI wiring + bootstrap
internal/config   JSON config
internal/session  event log, projection, masking
internal/sandbox  bash exec, group kill, traces
internal/llm      OpenAI-compatible SSE client, retries
internal/loop     the turn loop (the only orchestrator)
```

## Development

```sh
go test ./...
go build -o qwe ./cmd/qwe
```
