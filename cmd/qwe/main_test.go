package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"qwe/internal/config"
	"qwe/internal/llm"
	"qwe/internal/loop"
	"qwe/internal/session"
)

// sseChunk builds one SSE data event line pair.
func sseChunk(v any) string {
	raw, _ := json.Marshal(v)
	return "data: " + string(raw) + "\n\n"
}

// TestEndToEndSmoke runs the full stack against a scripted local
// OpenAI-compatible server: tool call turn, then final reply.
func TestEndToEndSmoke(t *testing.T) {
	dir := t.TempDir()
	old, _ := os.Getwd()
	os.Chdir(dir)
	t.Cleanup(func() { os.Chdir(old) })

	var turns int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		turns++
		w.Header().Set("Content-Type", "text/event-stream")
		if turns == 1 {
			_, _ = w.Write([]byte(sseChunk(map[string]any{
				"choices": []any{map[string]any{"delta": map[string]any{
					"tool_calls": []any{map[string]any{
						"index": 0, "id": "call_e2e",
						"function": map[string]any{"name": "bash", "arguments": `{"command":"echo smoke-ok"}`},
					}},
				}, "finish_reason": "tool_calls"}},
			})))
		} else {
			_, _ = w.Write([]byte(sseChunk(map[string]any{
				"choices": []any{map[string]any{
					"delta":         map[string]any{"content": "smoke finished"},
					"finish_reason": "stop",
				}},
				"usage": map[string]any{"prompt_tokens": 42, "completion_tokens": 5},
			})))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		}
	}))
	t.Cleanup(srv.Close)

	cfgPath := filepath.Join(dir, "config.json")
	cfgBody := `{"model":"test-model","endpoint":"` + srv.URL + `","token":"tok","context_limit":1000,"output_token_limit":100}`
	if err := os.WriteFile(cfgPath, []byte(cfgBody), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := bootstrap(dir); err != nil {
		t.Fatal(err)
	}

	store, err := session.Open(filepath.Join(dir, ".qwe", "sessions", "t.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	var out strings.Builder
	l := loop.New(loop.Deps{
		Cfg:   cfg,
		Store: store,
		Bash:  newBashAt(dir),
		LLM:   llm.New(llm.Config{Endpoint: srv.URL, Token: "tok"}),
		Tools: []llm.Tool{bashToolSpec()},
		Paths: loop.Paths{
			PromptMD: filepath.Join(dir, ".qwe", "prompt.md"),
			AgentsMD: filepath.Join(dir, "AGENTS.md"),
		},
		Stdout: &out,
	})
	if code := l.Run(context.Background(), "run the smoke test"); code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if turns != 2 {
		t.Fatalf("model calls=%d, want 2", turns)
	}
	// the tool really ran and its result reached the second request
	if !strings.Contains(out.String(), "smoke finished") {
		t.Fatalf("no final reply in output: %s", out.String())
	}
	if !strings.Contains(out.String(), " bash: echo smoke-ok [exit 0") {
		t.Fatalf("no tool line: %s", out.String())
	}
	// events persisted
	types := []string{}
	for _, ev := range store.Events() {
		types = append(types, ev.Type)
	}
	want := "user_prompt,assistant_message,tool_call,tool_exec,assistant_message"
	if strings.Join(types, ",") != want {
		t.Fatalf("events: %v", types)
	}
	// bootstrap layout: exactly the allowed artifacts
	for _, p := range []string{".qwe/prompt.md", ".qwe/sessions", ".qwe/traces"} {
		if _, err := os.Stat(filepath.Join(dir, p)); err != nil {
			t.Fatalf("bootstrap missing %s", p)
		}
	}
	for _, p := range []string{".AGENTS.md", ".qwe/todo.md", ".qwe/memory", ".qwe/skills", ".qwe/trace"} {
		if _, err := os.Stat(filepath.Join(dir, p)); !os.IsNotExist(err) {
			t.Fatalf("legacy artifact present: %s", p)
		}
	}
	prompt, _ := os.ReadFile(filepath.Join(dir, ".qwe", "prompt.md"))
	if !strings.Contains(string(prompt), "scratchpad") || !strings.Contains(string(prompt), ".qwe/traces/<id>.out") {
		t.Fatalf("prompt.md content wrong: %q", string(prompt))
	}
	// metrics line printed
	if !strings.Contains(out.String(), "metrics: cache_hit_tokens 0 cache_hit_rate 0.0% input_tokens 42 output_tokens 5") {
		t.Fatalf("metrics: %s", out.String())
	}
}

// TestResumeContinuesSession: second Run on the same store appends, not overwrites.
func TestResumeContinuesSession(t *testing.T) {
	dir := t.TempDir()
	store, err := session.Open(filepath.Join(dir, "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Append(session.NewUserPrompt(1, "first")); err != nil {
		t.Fatal(err)
	}
	store.Close()

	store2, err := session.Open(filepath.Join(dir, "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer store2.Close()
	var out strings.Builder
	ll := &scriptedLLM{replies: [][]llm.Delta{{{Text: "resumed", Finish: "stop"}}}}
	l := loop.New(loop.Deps{
		Cfg:    testCfg(),
		Store:  store2,
		Bash:   &fakeBash{},
		LLM:    ll,
		Tools:  []llm.Tool{{Type: "function", Function: llm.ToolFunc{Name: "bash"}}},
		Stdout: &out,
	})
	if code := l.Run(context.Background(), "second"); code != 0 {
		t.Fatalf("exit=%d", code)
	}
	// new turn numbering continues from 1 -> next is 2
	if store2.Events()[1].Turn != 2 {
		t.Fatalf("resume turn: %+v", store2.Events()[1])
	}
}
