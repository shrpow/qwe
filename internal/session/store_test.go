package session

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func openTemp(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func TestAppendReadRoundTrip(t *testing.T) {
	s := openTemp(t)
	ec := 0
	in := []Event{
		NewUserPrompt(1, "fix the failing tests"),
		NewAssistantMessage(1, "listing files", "need layout", &Usage{InputTokens: 100, OutputTokens: 10}),
		NewToolCall(1, "call_1", "bash", `{"command":"ls"}`),
		NewToolExec(1, "call_1", ec, 640, false, 5312, "trace1.out", true, "total 24"),
		NewBatchMasked(2, []string{"id1", "id2"}),
		NewError(2, "HTTP 429"),
	}
	for _, ev := range in {
		if err := s.Append(ev); err != nil {
			t.Fatal(err)
		}
	}
	got := s.Events()
	if len(got) != len(in) {
		t.Fatalf("got %d events, want %d", len(got), len(in))
	}
	for i := range in {
		if got[i].Type != in[i].Type || got[i].Text != in[i].Text {
			t.Fatalf("event %d mismatch: %+v vs %+v", i, got[i], in[i])
		}
		if got[i].ID == "" || got[i].TS == 0 {
			t.Fatalf("event %d not stamped: %+v", i, got[i])
		}
	}
	if got[3].Exit() != 0 || got[3].DurationMS == nil || *got[3].DurationMS != 640 {
		t.Fatalf("tool_exec fields lost: %+v", got[3])
	}
	if got[2].Name != "bash" || got[2].Arguments != `{"command":"ls"}` {
		t.Fatalf("tool_call fields lost: %+v", got[2])
	}
	if got[1].Usage == nil || got[1].Usage.InputTokens != 100 {
		t.Fatalf("usage lost: %+v", got[1])
	}
}

func TestIDsStrictlyIncreasing(t *testing.T) {
	s := openTemp(t)
	prev := ""
	for i := 0; i < 500; i++ {
		if err := s.Append(NewUserPrompt(1, "x")); err != nil {
			t.Fatal(err)
		}
		id := s.events[len(s.events)-1].ID
		if prev != "" && id <= prev {
			t.Fatalf("id %q not greater than %q at %d", id, prev, i)
		}
		prev = id
	}
}

func TestReloadPreservesEvents(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "session.jsonl")
	s1, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := s1.Append(NewUserPrompt(1, "hello")); err != nil {
		t.Fatal(err)
	}
	s1.Close()
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	if len(s2.Events()) != 1 {
		t.Fatalf("reload lost events: %+v", s2.Events())
	}
}

func TestRepairSynthesizesOrphanToolExec(t *testing.T) {
	s := openTemp(t)
	if err := s.Append(NewToolCall(1, "call_a", "bash", "{}")); err != nil {
		t.Fatal(err)
	}
	if err := s.Append(NewToolExec(1, "call_b", 0, 1, false, 1, "", true, "ok")); err != nil {
		t.Fatal(err)
	}
	if err := s.Append(NewToolCall(2, "call_c", "bash", "{}")); err != nil {
		t.Fatal(err)
	}
	appended, err := s.Repair()
	if err != nil {
		t.Fatal(err)
	}
	if len(appended) != 2 {
		t.Fatalf("repaired %d, want 2", len(appended))
	}
	for _, ev := range appended {
		if ev.Type != TypeToolExec || ev.Exit() != -1 {
			t.Fatalf("bad synthetic event: %+v", ev)
		}
		if !strings.Contains(ev.Output, "no result") {
			t.Fatalf("bad output: %q", ev.Output)
		}
	}
	// call_b already had a result: not repaired
	if appended[0].CallID != "call_a" || appended[1].CallID != "call_c" {
		t.Fatalf("wrong repair targets: %+v", appended)
	}
	// second run: idempotent
	again, err := s.Repair()
	if err != nil || len(again) != 0 {
		t.Fatalf("repair not idempotent: %d %v", len(again), err)
	}
	// persisted
	s.Close()
	s2, err := Open(s.path)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	n := 0
	for _, ev := range s2.Events() {
		if ev.Type == TypeToolExec && ev.Exit() == -1 {
			n++
		}
	}
	if n != 2 {
		t.Fatalf("synthetic events not persisted: %d", n)
	}
}

func TestAppendAtomicLineFormat(t *testing.T) {
	s := openTemp(t)
	if err := s.Append(NewUserPrompt(1, "hi")); err != nil {
		t.Fatal(err)
	}
	s.Close()
	raw, err := os.ReadFile(s.path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	if len(lines) != 1 {
		t.Fatalf("want 1 line, got %d", len(lines))
	}
	if !strings.HasPrefix(lines[0], `{"v":1,"id":"`) || !strings.Contains(lines[0], `"type":"user_prompt"`) {
		t.Fatalf("bad line format: %s", lines[0])
	}
}

func TestLoadRejectsForeignSchemaVersion(t *testing.T) {
	p := filepath.Join(t.TempDir(), "s.jsonl")
	for _, line := range []string{
		`{"v":2,"id":"x","ts":1,"turn":1,"type":"user_prompt"}`,
	} {
		if err := os.WriteFile(p, []byte(line+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(p); err == nil || !strings.Contains(err.Error(), "unsupported schema version 2") {
			t.Fatalf("v=2 accepted: %v", err)
		}
	}
	// missing v (old logs) must be rejected too
	if err := os.WriteFile(p, []byte(`{"id":"x","ts":1,"turn":1,"type":"user_prompt"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(p); err == nil || !strings.Contains(err.Error(), "unsupported schema version 0") {
		t.Fatalf("legacy v=0 accepted: %v", err)
	}
}
