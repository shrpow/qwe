# qwe — working rules

Minimalist Go coding agent: one tool (`bash`), append-only event log,
deterministic projection with batched masking. Pure stdlib, zero deps.

## Workflow
- All changes go through `wp` waypoint streams: plan → `wp stream new` →
  `wp add --invariant` → implement in the worktree → `wp verify` → `wp merge` → push.
- Milestone-by-milestone; no speculative code.

## Code
- Go 1.27+ stdlib only; no new dependencies, ever.
- `internal/*` packages never cross-import: config, session, sandbox, llm, loop.
- Wire structs and event serialization are byte-stable (KV-cache contract);
  no `map[string]any` in wire structs; `content` always serialized.
- No legacy-compatibility paths: remove dead code outright, no deprecation shims.
- Event log is append-only and bounded: big outputs offload to
  `.qwe/traces/<id>.out` (middle-truncated views in log); masking swaps
  stale big bodies for markers; failed outputs stay verbatim.
- Reasoning is client-side only: stored in events, streamed to CLI,
  never sent in dialog messages.

## Config
- Defaults in `internal/config` are user-owned; align tests, don't revert.

## Verify
- `gofmt -l cmd internal` must be empty; then `go vet ./... && go test ./...`
  (use `-count=1`, `-race` for concurrency-sensitive packages).
- Live tests only via provider `gonka`; never `alibaba`.

## Commits
- Concise English subject lines, one logical change per commit; push to origin.
