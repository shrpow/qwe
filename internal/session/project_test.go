package session

import (
	"encoding/json"
	"strings"
	"testing"
)

func i64(v int64) *int64 { return &v }

func fixtureEvents() []Event {
	return []Event{
		NewUserPrompt(1, "fix the failing tests"),
		NewAssistantMessage(1, "listing files", "need layout", &Usage{InputTokens: 100, CachedTokens: 50, OutputTokens: 10}),
		NewToolCall(1, "c1", "bash", `{"command":"ls -la"}`),
		NewToolExec(1, "c1", 0, 5, false, 5000, "t1.out", false, "total 24"),
		NewUserPrompt(2, "now run the build"),
		NewToolCall(2, "c2", "bash", `{"command":"make"}`),
		NewToolExec(2, "c2", 1, 900, false, 900, "t2.out", true, "error: undefined: foo"),
	}
}

func TestProjectGoldenDeterminism(t *testing.T) {
	in := ProjectInput{
		Events: fixtureEvents(), System: "static system",
		InlineMaxBytes: 2048,
	}
	a, err := json.Marshal(Project(in).Messages)
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(Project(in).Messages)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Fatal("projection not deterministic")
	}
	if len(a) == 0 {
		t.Fatal("empty projection")
	}
}

func TestProjectGroupingAssistantToolCalls(t *testing.T) {
	evs := []Event{
		NewUserPrompt(1, "go"),
		NewAssistantMessage(1, "I will look", "thinking", nil),
		NewToolCall(1, "c1", "bash", `{"command":"ls"}`),
		NewToolCall(1, "c2", "bash", `{"command":"pwd"}`),
		NewToolExec(1, "c1", 0, 1, false, 3, "", true, "aaa"),
		NewToolExec(1, "c2", 0, 1, false, 3, "", true, "bbb"),
	}
	p := Project(ProjectInput{Events: evs, InlineMaxBytes: 2048})
	// system omitted; expect user, assistant(+2 calls), tool, tool
	if len(p.Messages) != 4 {
		t.Fatalf("want 4 messages, got %d: %+v", len(p.Messages), p.Messages)
	}
	as := p.Messages[1]
	if as.Role != "assistant" || len(as.ToolCalls) != 2 || as.ToolCalls[0].ID != "c1" || as.ToolCalls[1].ID != "c2" {
		t.Fatalf("grouping broken: %+v", as)
	}
	if as.ToolCalls[0].Function.Arguments != `{"command":"ls"}` {
		t.Fatalf("args lost: %+v", as.ToolCalls[0])
	}
	if p.Messages[2].Role != "tool" || p.Messages[2].ToolCallID != "c1" || p.Messages[2].Content != "aaa" {
		t.Fatalf("tool msg broken: %+v", p.Messages[2])
	}
}

func TestProjectFailedOutputVerbatimEvenIfMasked(t *testing.T) {
	evs := fixtureEvents()
	// mask the failed tool_exec id: masking must NOT apply to failures
	var failID string
	for _, ev := range evs {
		if ev.Type == TypeToolExec && ev.Exit() != 0 {
			failID = ev.ID
		}
	}
	evs = append(evs, NewBatchMasked(3, []string{failID}))
	p := Project(ProjectInput{Events: evs, InlineMaxBytes: 2048})
	found := ""
	for _, m := range p.Messages {
		if m.ToolCallID == "c2" {
			found = m.Content
		}
	}
	if found != "error: undefined: foo" {
		t.Fatalf("failed output not verbatim: %q", found)
	}
}

func TestProjectMaskedMarker(t *testing.T) {
	evs := fixtureEvents()
	var okID, trace string
	for _, ev := range evs {
		if ev.Type == TypeToolExec && ev.Exit() == 0 {
			okID, trace = ev.ID, ev.Trace
		}
	}
	evs = append(evs, NewBatchMasked(3, []string{okID}))
	p := Project(ProjectInput{Events: evs, InlineMaxBytes: 2048})
	found := ""
	for _, m := range p.Messages {
		if m.ToolCallID == "c1" {
			found = m.Content
		}
	}
	want := "[Output offloaded -> .qwe/traces/" + trace + "]"
	if found != want {
		t.Fatalf("marker wrong: %q", found)
	}
}

func TestReasoningStoredButNeverProjected(t *testing.T) {
	evs := []Event{
		NewUserPrompt(1, "go"),
		NewAssistantMessage(1, "", "secret chain of thought", nil),
		NewToolCall(1, "c1", "bash", `{"command":"ls"}`),
		NewToolExec(1, "c1", 0, 1, false, 3, "", true, "aaa"),
	}
	// client-side record keeps the reasoning
	if evs[1].Reasoning != "secret chain of thought" {
		t.Fatal("reasoning not stored in event")
	}
	b, err := json.Marshal(Project(ProjectInput{Events: evs, InlineMaxBytes: 2048}).Messages)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "reasoning") || strings.Contains(string(b), "secret") {
		t.Fatalf("reasoning leaked into projection: %s", b)
	}
	// tool-call-only assistant: content key present as ""
	if !strings.Contains(string(b), `"content":""`) {
		t.Fatalf("content key missing for assistant with calls: %s", b)
	}
}

func TestMaskCandidatesByBodySize(t *testing.T) {
	// bounded view (body <= inlineMax) is never a candidate, even though
	// the raw output was huge; full body above inlineMax is a candidate
	evs := []Event{
		NewUserPrompt(1, "x"),
		NewToolExec(1, "v", 0, 1, false, 90000, "v.out", true, strings.Repeat("v", 2048)), // view
		NewToolExec(1, "f", 0, 1, false, 3000, "f.out", true, strings.Repeat("f", 3000)),  // full body
	}
	got := MaskCandidates(evs, 2048, 1<<30, 0, 50) // only age applies
	if len(got) != 1 || got[0].CallID != "f" {
		t.Fatalf("body-size candidacy broken: %+v", got)
	}
}

func TestProjectErrorBecomesHarnessNote(t *testing.T) {
	evs := []Event{NewError(1, "HTTP 429: rate limit")}
	p := Project(ProjectInput{Events: evs, InlineMaxBytes: 10})
	if p.Messages[0].Role != "user" || p.Messages[0].Content != "[harness] HTTP 429: rate limit" {
		t.Fatalf("error projection wrong: %+v", p.Messages[0])
	}
}

func TestMaskCandidatesDualThresholdOR(t *testing.T) {
	mk := func(id, trace string, turn int, bytes int64) Event {
		return NewToolExec(turn, "c_"+id, 0, 1, false, bytes, trace, true, strings.Repeat("o", int(bytes)))
	}
	// turnNow=100, keepRecentTurns=8, keepRecentTokens huge (only age applies)
	evs := []Event{
		NewUserPrompt(1, "x"),
		mk("old", "a.out", 90, 3000),  // age 10 > 8 => eligible
		mk("edge", "b.out", 93, 3000), // age 7 => not eligible
		mk("mid", "c.out", 92, 3000),  // age 8, not > 8 => not eligible (strict >)
	}
	got := MaskCandidates(evs, 2048, 1<<30, 8, 100)
	if len(got) != 1 || got[0].Trace != "a.out" {
		t.Fatalf("age threshold broken: %+v", got)
	}
	// now only token distance applies: keepRecentTurns huge
	// after "old": edge+mid projected ~ (3000+32)/4*2 => 1516 > 4096? no.
	// build a big tail: add a huge assistant message after all execs
	evs2 := append(append([]Event{}, evs...),
		NewAssistantMessage(99, strings.Repeat("z", 40000), "", nil)) // 10000 tokens after
	got2 := MaskCandidates(evs2, 2048, 5000, 1<<30, 100)
	// candidates: old (distance after = ~ (3000+32)*2/4 + 10000 = 11516 > 5000 => eligible),
	// edge (distance after ~ 758+10000 > 5000 => eligible), mid (same => eligible)
	if len(got2) != 3 {
		t.Fatalf("token distance threshold broken: %d", len(got2))
	}
}

func TestMaskCandidatesIneligibleKinds(t *testing.T) {
	evs := []Event{
		NewUserPrompt(1, "x"),
		NewToolExec(1, "f", 1, 1, false, 90000, "f.out", false, "fail"), // failed
		NewToolExec(1, "s", 0, 1, false, 100, "s.out", true, "small"),   // small
		NewToolExec(1, "m", 0, 1, false, 90000, "", false, "no-trace"),  // no trace
	}
	got := MaskCandidates(evs, 2048, 0, 0, 5)
	if len(got) != 0 {
		t.Fatalf("none should be eligible: %+v", got)
	}
}

func TestMaskCandidatesExcludesAlreadyMasked(t *testing.T) {
	old := NewToolExec(1, "c", 0, 1, false, 9000, "t.out", true, strings.Repeat("o", 9000))
	evs := []Event{NewUserPrompt(1, "x"), old, NewBatchMasked(2, []string{old.ID})}
	if got := MaskCandidates(evs, 2048, 0, 0, 50); len(got) != 0 {
		t.Fatalf("masked event eligible again: %+v", got)
	}
}
