package loop

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"qwe/internal/config"
	"qwe/internal/llm"
	"qwe/internal/sandbox"
	"qwe/internal/session"
)

// fakeLLM replays scripted replies in order.
type fakeLLM struct {
	replies [][]llm.Delta
	usage   llm.Usage
	calls   int
	gotReq  []llm.Request
}

func (f *fakeLLM) Stream(_ context.Context, req llm.Request, emit func(llm.Delta) error, _ func(int, error)) (llm.Usage, error) {
	f.calls++
	f.gotReq = append(f.gotReq, req)
	if f.calls > len(f.replies) {
		return f.usage, fmt.Errorf("no scripted reply %d", f.calls)
	}
	for _, d := range f.replies[f.calls-1] {
		if err := emit(d); err != nil {
			return f.usage, err
		}
	}
	return f.usage, nil
}

// fakeBash returns scripted sandbox results.
type fakeBash struct {
	results []sandbox.Result
	got     []string
}

func (f *fakeBash) Run(_ context.Context, command string, _ time.Duration) (sandbox.Result, error) {
	f.got = append(f.got, command)
	if len(f.results) == 0 {
		return sandbox.Result{}, nil
	}
	r := f.results[0]
	f.results = f.results[1:]
	return r, nil
}

func testCfg() config.Config {
	effort := "" // omit reasoning_effort in test requests
	return config.Config{
		Model: "m1", Endpoint: "http://x", ContextLimit: 1000, OutputTokenLimit: 100,
		KeepRecentTokens: 16000, KeepRecentTurns: 8, MaskBatchTurns: 5,
		InlineOutputMaxBytes: 2048, FullOutputMaxBytes: 4096, CommandTimeoutSec: 10,
		MaxRetries: 3, RetryTimeoutMS: 2000,
		ReasoningEffort: &effort,
	}
}

func newTestLoop(t *testing.T, ll *fakeLLM, bash *fakeBash) (*Loop, *session.Store, *strings.Builder) {
	t.Helper()
	dir := t.TempDir()
	st, err := session.Open(filepath.Join(dir, "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	var sb strings.Builder
	l := New(Deps{
		Cfg: testCfg(), Store: st, Bash: bash, LLM: ll,
		Tools:  []llm.Tool{{Type: "function", Function: llm.ToolFunc{Name: "bash"}}},
		Paths:  Paths{PromptMD: filepath.Join(dir, "prompt.md")},
		Stdout: &sb,
	})
	return l, st, &sb
}

func toolCallDeltas(id, command string) []llm.Delta {
	return []llm.Delta{
		{ToolIndex: 0, ToolID: id, ToolName: "bash", ToolArgsDelta: `{"command":"` + command + `"}`},
		{Finish: "tool_calls"},
	}
}

func TestTextOnlyReplyEndsTask(t *testing.T) {
	ll := &fakeLLM{replies: [][]llm.Delta{{{Text: "all done", Finish: "stop"}}}, usage: llm.Usage{Input: 10, Output: 2}}
	l, st, out := newTestLoop(t, ll, &fakeBash{})
	code := l.Run(context.Background(), "say hi")
	if code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	types := evTypes(st.Events())
	if len(types) != 2 || types[0] != session.TypeUserPrompt || types[1] != session.TypeAssistantMessage {
		t.Fatalf("events: %v", types)
	}
	if st.Events()[1].Text != "all done" {
		t.Fatalf("text: %q", st.Events()[1].Text)
	}
}

func TestToolCallExecutesAndContinues(t *testing.T) {
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			toolCallDeltas("c1", "echo hi"),
			{{Text: "done", Finish: "stop"}},
		},
		usage: llm.Usage{Input: 10, Output: 2},
	}
	bash := &fakeBash{results: []sandbox.Result{
		{ExitCode: 0, Output: []byte("hi"), Duration: 100 * time.Millisecond, TracePath: "/tmp/x.out"},
	}}
	l, st, out := newTestLoop(t, ll, bash)
	code := l.Run(context.Background(), "run echo")
	if code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if len(bash.got) != 1 || bash.got[0] != "echo hi" {
		t.Fatalf("bash got: %v", bash.got)
	}
	types := evTypes(st.Events())
	want := []string{session.TypeUserPrompt, session.TypeAssistantMessage, session.TypeToolCall, session.TypeToolExec, session.TypeAssistantMessage}
	if len(types) != len(want) {
		t.Fatalf("events: %v", types)
	}
	for i := range want {
		if types[i] != want[i] {
			t.Fatalf("events: %v, want %v", types, want)
		}
	}
	// second model call saw the tool result
	req2 := ll.gotReq[1]
	if len(req2.Messages) < 2 || req2.Messages[len(req2.Messages)-1].ToolCallID != "c1" {
		t.Fatalf("tool message missing: %+v", req2.Messages)
	}
	if !strings.Contains(out.String(), " bash: echo hi [exit 0, 0.1s]") {
		t.Fatalf("tool line: %s", out.String())
	}
}

func TestBigOutputOffloadsToBoundedView(t *testing.T) {
	big := []byte(strings.Repeat("A", 5000) + strings.Repeat("B", 5000))
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			toolCallDeltas("c1", "produce-big"),
			{{Text: "done", Finish: "stop"}},
		},
	}
	bash := &fakeBash{results: []sandbox.Result{
		{ExitCode: 0, Output: big, TracePath: "/tmp/traces/xyz.out"},
	}}
	l, st, _ := newTestLoop(t, ll, bash)
	if code := l.Run(context.Background(), "run"); code != 0 {
		t.Fatal("should finish")
	}
	var exec *session.Event
	for _, ev := range st.Events() {
		if ev.Type == session.TypeToolExec {
			exec = &ev
		}
	}
	if exec == nil {
		t.Fatal("no exec event")
	}
	if exec.Bytes != int64(len(big)) || !exec.Inlined {
		t.Fatalf("bytes=%d inlined=%v, want full size + inlined", exec.Bytes, exec.Inlined)
	}
	if len(exec.Output) > l.cfg.InlineOutputMaxBytes {
		t.Fatalf("view exceeds limit: %d", len(exec.Output))
	}
	if !strings.HasPrefix(exec.Output, strings.Repeat("A", 900)) {
		t.Fatal("head missing in view")
	}
	if !strings.HasSuffix(exec.Output, strings.Repeat("B", 900)) {
		t.Fatal("tail missing in view")
	}
	if !strings.Contains(exec.Output, "bytes truncated; full output: .qwe/traces/xyz.out") {
		t.Fatalf("elision note wrong: %q", exec.Output[900:1000])
	}
}

func TestMediumOutputStoredFull(t *testing.T) {
	body := []byte(strings.Repeat("m", 3000)) // <= FullOutputMaxBytes(4096)
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			toolCallDeltas("c1", "produce-medium"),
			{{Text: "done", Finish: "stop"}},
		},
	}
	bash := &fakeBash{results: []sandbox.Result{
		{ExitCode: 0, Output: body, TracePath: "/tmp/traces/m.out"},
	}}
	l, st, _ := newTestLoop(t, ll, bash)
	if code := l.Run(context.Background(), "run"); code != 0 {
		t.Fatal("should finish")
	}
	var exec *session.Event
	for _, ev := range st.Events() {
		if ev.Type == session.TypeToolExec {
			exec = &ev
		}
	}
	if exec == nil || exec.Bytes != int64(len(body)) || string(exec.Output) != string(body) {
		t.Fatalf("medium output must be stored full: %+v", exec)
	}
	// it is a mask candidate: the model saw a full body above inlineMax
	if got := session.MaskCandidates(st.Events(), l.cfg.InlineOutputMaxBytes, 0, 1<<30, 99); len(got) != 1 || got[0].ID != exec.ID {
		t.Fatalf("medium body not mask-eligible: %+v", got)
	}
}

func TestFailedBigOutputNeverReachesModelVerbatim(t *testing.T) {
	big := []byte(strings.Repeat("E", 10000))
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			toolCallDeltas("c1", "fail-big"),
			{{Text: "done", Finish: "stop"}},
		},
	}
	bash := &fakeBash{results: []sandbox.Result{
		{ExitCode: 1, Output: big, TracePath: "/tmp/traces/fail.out"},
	}}
	l, st, _ := newTestLoop(t, ll, bash)
	if code := l.Run(context.Background(), "run"); code != 0 {
		t.Fatal("should finish")
	}
	var exec *session.Event
	for _, ev := range st.Events() {
		if ev.Type == session.TypeToolExec {
			exec = &ev
		}
	}
	if exec == nil || exec.Bytes != int64(len(big)) || !exec.Inlined {
		t.Fatalf("exec event: %+v", exec)
	}
	// event stores a bounded view, not the full 10KB
	if len(exec.Output) > l.cfg.InlineOutputMaxBytes || !strings.Contains(exec.Output, "bytes truncated") {
		t.Fatalf("failed output not truncated: len=%d", len(exec.Output))
	}
	// and the model sees exactly that bounded view
	req2 := ll.gotReq[1]
	var toolMsg string
	for _, m := range req2.Messages {
		if m.ToolCallID == "c1" {
			toolMsg = m.Content
		}
	}
	if toolMsg != exec.Output {
		t.Fatalf("model content != stored view (len=%d vs %d)", len(toolMsg), len(exec.Output))
	}
	if strings.Contains(toolMsg, strings.Repeat("E", 5000)) {
		t.Fatal("full long output leaked to the model")
	}
}

func TestInvalidArgsBecomeErrorResult(t *testing.T) {
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			{{ToolIndex: 0, ToolID: "c1", ToolName: "bash", ToolArgsDelta: `not json`}, {Finish: "tool_calls"}},
			{{Text: "ok", Finish: "stop"}},
		},
	}
	l, st, _ := newTestLoop(t, ll, &fakeBash{})
	if code := l.Run(context.Background(), "go"); code != 0 {
		t.Fatal("should finish")
	}
	var exec *session.Event
	for _, ev := range st.Events() {
		if ev.Type == session.TypeToolExec {
			exec = &ev
		}
	}
	if exec == nil || exec.Exit() != 1 || !strings.Contains(exec.Output, "invalid tool arguments") {
		t.Fatalf("bad exec event: %+v", exec)
	}
}

func TestEmptyReplyGuardRetriesThenErrors(t *testing.T) {
	ll := &fakeLLM{replies: [][]llm.Delta{{}, {}, {}}}
	l, st, out := newTestLoop(t, ll, &fakeBash{})
	if code := l.Run(context.Background(), "x"); code != 1 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if ll.calls != 3 {
		t.Fatalf("calls=%d, want 3", ll.calls)
	}
	// no assistant messages in the log: no context pollution
	for _, ev := range st.Events() {
		if ev.Type == session.TypeAssistantMessage {
			t.Fatal("empty reply polluted the log")
		}
	}
	var errEv bool
	for _, ev := range st.Events() {
		if ev.Type == session.TypeError && strings.Contains(ev.Text, "empty model reply") {
			errEv = true
		}
	}
	if !errEv {
		t.Fatal("error event missing")
	}
}

func TestMetricsLineFormat(t *testing.T) {
	ll := &fakeLLM{replies: [][]llm.Delta{{{Text: "done", Finish: "stop"}}}, usage: llm.Usage{Input: 200, Cached: 100, Output: 50}}
	l, _, out := newTestLoop(t, ll, &fakeBash{})
	_ = l.Run(context.Background(), "x")
	s := out.String()
	want := "metrics: cache_hit_tokens 100 cache_hit_rate 50.0% input_tokens 200 output_tokens 50 total_session_tokens 250 context_utilization 20.0% (200/1000)"
	if !strings.Contains(s, want) {
		t.Fatalf("metrics line:\n got %s\nwant contains %q", s, want)
	}
}

func TestMaskBatchFiredOnCadence(t *testing.T) {
	dir := t.TempDir()
	st, _ := session.Open(filepath.Join(dir, "session.jsonl"))
	defer st.Close()
	// seed 4 finished turns ending at turn 4, with one big successful exec
	for turn := 1; turn <= 4; turn++ {
		_ = st.Append(session.NewUserPrompt(turn, "t"))
		_ = st.Append(session.NewAssistantMessage(turn, "", "", nil))
		_ = st.Append(session.NewToolCall(turn, fmt.Sprintf("c%d", turn), "bash", `{"command":"big"}`))
		_ = st.Append(session.NewToolExec(turn, fmt.Sprintf("c%d", turn), 0, 1, false, 9000, "big.out", true, strings.Repeat("x", 9000)))
	}
	var sb strings.Builder
	cfg := testCfg()
	cfg.KeepRecentTurns = 2 // make old execs eligible by age
	// one reply with a tool call at turn 5 (the cadence boundary) then final
	ll := &fakeLLM{
		replies: [][]llm.Delta{
			toolCallDeltas("c9", "true"),
			{{Text: "fin", Finish: "stop"}},
		},
	}
	bash := &fakeBash{results: []sandbox.Result{{ExitCode: 0, Output: []byte("ok"), TracePath: "/tmp/y.out"}}}
	l := New(Deps{Cfg: cfg, Store: st, Bash: bash, LLM: ll, Paths: Paths{PromptMD: filepath.Join(dir, "prompt.md")}, Stdout: &sb})
	if code := l.Run(context.Background(), ""); code != 0 {
		t.Fatalf("exit=%d %s", code, sb.String())
	}
	var masked []string
	for _, ev := range st.Events() {
		if ev.Type == session.TypeBatchMasked {
			masked = ev.Masked
		}
	}
	if len(masked) == 0 {
		t.Fatalf("no batch_masked at turn 5: %v", evTypes(st.Events()))
	}
	var seededOld []string
	for _, ev := range st.Events() {
		if ev.Type == session.TypeToolExec && (ev.CallID == "c1" || ev.CallID == "c2") {
			seededOld = append(seededOld, ev.ID)
		}
	}
	// masked events must include the seeded old execs (c1: age 4, c2: age 3 > 2)
	if len(masked) != 2 {
		t.Fatalf("masked %d, want 2 (c1+c2): %v", len(masked), masked)
	}
	for _, id := range seededOld {
		found := false
		for _, m := range masked {
			if m == id {
				found = true
			}
		}
		if !found {
			t.Fatalf("old exec %s not masked: %v", id, masked)
		}
	}
}

func TestRepairRunsBeforeFirstProjection(t *testing.T) {
	dir := t.TempDir()
	st, _ := session.Open(filepath.Join(dir, "session.jsonl"))
	defer st.Close()
	_ = st.Append(session.NewUserPrompt(1, "x"))
	_ = st.Append(session.NewAssistantMessage(1, "", "", nil))
	_ = st.Append(session.NewToolCall(1, "orphan", "bash", `{"command":"ls"}`))
	// simulate crash: no tool_exec for orphan
	ll := &fakeLLM{replies: [][]llm.Delta{{{Text: "resumed", Finish: "stop"}}}}
	var sb strings.Builder
	l := New(Deps{Cfg: testCfg(), Store: st, Bash: &fakeBash{}, LLM: ll, Paths: Paths{}, Stdout: &sb})
	if code := l.Run(context.Background(), ""); code != 0 {
		t.Fatalf("exit=%d", code)
	}
	// the first request must contain a tool message answering the orphan call
	msgs := ll.gotReq[0].Messages
	found := false
	for _, m := range msgs {
		if m.ToolCallID == "orphan" && m.Role == "tool" && strings.Contains(m.Content, "no result") {
			found = true
		}
	}
	if !found {
		t.Fatalf("orphan not repaired into request: %+v", msgs)
	}
}

func TestNoTailInRequest(t *testing.T) {
	ll := &fakeLLM{replies: [][]llm.Delta{{{Text: "ok", Finish: "stop"}}}}
	var sb strings.Builder
	l := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: ll, Paths: Paths{}, Stdout: &sb})
	_ = l.Run(context.Background(), "x")
	msgs := ll.gotReq[0].Messages
	last := msgs[len(msgs)-1]
	if last.Role != "user" || last.Content != "x" {
		t.Fatalf("request must end with the bare user prompt: %+v", last)
	}
	for _, m := range msgs {
		if strings.Contains(m.Content, "[harness] turn ") {
			t.Fatalf("stale tail in request: %+v", m)
		}
	}
}

func TestReasoningTextSeparatedOnOutput(t *testing.T) {
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Reasoning: "thinking hard"}, {Text: "answer"}, {Text: " done", Finish: "stop"}},
	}}
	var sb strings.Builder
	l := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: ll, Paths: Paths{}, Stdout: &sb})
	_ = l.Run(context.Background(), "x")
	out := sb.String()
	// uniform lines: "<ts> thought: ..." then "<ts> answer: ..."
	thought := regexp.MustCompile(`\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d thought: thinking hard\n`)
	answer := regexp.MustCompile(`\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d answer: answer done\n`)
	if !thought.MatchString(out) || !answer.MatchString(out) {
		t.Fatalf("segments not uniformly prefixed: %q", out)
	}
}

func TestAnswerStartTrimmed(t *testing.T) {
	// leading U+2060/spaces across deltas: no "answer:" line until real text
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Text: "\u2060  \n"}, {Text: " real"}, {Finish: "stop"}},
	}}
	var sb strings.Builder
	l := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: ll, Paths: Paths{}, Stdout: &sb})
	_ = l.Run(context.Background(), "x")
	out := sb.String()
	if strings.Count(out, "answer:") != 1 {
		t.Fatalf("answer line must open exactly once: %q", out)
	}
	if !strings.Contains(out, " answer: real") {
		t.Fatalf("trimmed answer missing: %q", out)
	}
	ev := l.store.Events()[1]
	if ev.Text != "real" {
		t.Fatalf("event text: %q", ev.Text)
	}
}

func TestReplyTailTrimmedBeforeToolCall(t *testing.T) {
	// provider adds "\n\n" before the tool_calls block: the hold-back
	// buffer must keep those runes out of the canvas and the journal
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Text: "make a plan"}, {Text: "\n\n\n"}, toolCallDeltas("c1", "echo hi")[0], {Finish: "tool_calls"}},
		{{Text: "done", Finish: "stop"}},
	}}
	bash := &fakeBash{results: []sandbox.Result{
		{ExitCode: 0, Output: []byte("hi"), Duration: 100 * time.Millisecond, TracePath: "/tmp/x.out"},
	}}
	l, st, out := newTestLoop(t, ll, bash)
	if code := l.Run(context.Background(), "x"); code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if strings.Contains(out.String(), "plan\n\n") {
		t.Fatalf("stray tail leaked to canvas: %q", out.String())
	}
	if !strings.Contains(out.String(), " answer: make a plan\n") {
		t.Fatalf("answer line wrong: %q", out.String())
	}
	if !strings.Contains(out.String(), " bash: echo hi [exit 0, 0.1s]") {
		t.Fatalf("tool line missing: %q", out.String())
	}
	ev := st.Events()[1]
	if ev.Text != "make a plan" {
		t.Fatalf("event text: %q", ev.Text)
	}
	// the pre-tool assistant message must project without the tail:
	// check every assistant prose in the turn-2 request
	msgs := l.project(2)
	for _, m := range msgs {
		if m.Role == "assistant" && m.Content == "make a plan\n\n\n" {
			t.Fatalf("tail leaked into projection: %q", m.Content)
		}
	}
}

func TestReplyTailInteriorWhitespaceKept(t *testing.T) {
	// only the trailing run is noise: interior blank lines survive
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Text: "line one\n"}, {Text: "\nline two\n\n", Finish: "stop"}},
	}}
	l, st, out := newTestLoop(t, ll, &fakeBash{})
	if code := l.Run(context.Background(), "x"); code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if !strings.Contains(out.String(), "line one\n\nline two") {
		t.Fatalf("interior newlines lost: %q", out.String())
	}
	if st.Events()[1].Text != "line one\n\nline two" {
		t.Fatalf("event text: %q", st.Events()[1].Text)
	}
}

func TestReplyTailTrimmedOnFinalAnswer(t *testing.T) {
	// final reply (no tools) gets the same tail treatment
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Text: "all done\n\n", Finish: "stop"}},
	}}
	l, st, out := newTestLoop(t, ll, &fakeBash{})
	if code := l.Run(context.Background(), "x"); code != 0 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if st.Events()[1].Text != "all done" {
		t.Fatalf("event text: %q", st.Events()[1].Text)
	}
	if strings.Contains(out.String(), "all done\n\n") {
		t.Fatalf("tail leaked to canvas: %q", out.String())
	}
	if !strings.Contains(out.String(), " answer: all done\n") {
		t.Fatalf("answer line wrong: %q", out.String())
	}
}

func TestReplyWhitespaceOnlyStillGuarded(t *testing.T) {
	// a reply of pure whitespace/Cf noise opens no answer segment and
	// falls into the empty-reply guard: retries, then the error path
	ll := &fakeLLM{replies: [][]llm.Delta{
		{{Text: "\n\n \u2060 \n", Finish: "stop"}},
		{{Text: "\n\n", Finish: "stop"}},
		{{Text: "\t \n", Finish: "stop"}},
	}}
	l, st, out := newTestLoop(t, ll, &fakeBash{})
	if code := l.Run(context.Background(), "x"); code != 1 {
		t.Fatalf("exit=%d out=%s", code, out.String())
	}
	if strings.Contains(out.String(), "answer:") {
		t.Fatalf("answer segment must not open: %q", out.String())
	}
	if !strings.Contains(out.String(), "empty model reply 3 times in a row") {
		t.Fatalf("guard error missing: %q", out.String())
	}
	for _, ev := range st.Events() {
		if ev.Type == session.TypeAssistantMessage {
			t.Fatalf("whitespace-only reply leaked into the log: %+v", ev)
		}
	}
}

func TestBuildSystemPromptThenAgents(t *testing.T) {
	dir := t.TempDir()
	prompt := filepath.Join(dir, "prompt.md")
	agents := filepath.Join(dir, "AGENTS.md")
	_ = os.WriteFile(prompt, []byte("# harness rules\n"), 0o600)
	_ = os.WriteFile(agents, []byte("# repo rules\n"), 0o600)
	l := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: &fakeLLM{},
		Paths: Paths{PromptMD: prompt, AgentsMD: agents}, Stdout: &strings.Builder{}})
	got := l.buildSystem()
	want := "# harness rules\n\n# repo rules"
	if got != want {
		t.Fatalf("system prefix wrong: %q, want %q", got, want)
	}
	// missing AGENTS.md: prompt only
	_ = os.Remove(agents)
	l2 := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: &fakeLLM{},
		Paths: Paths{PromptMD: prompt, AgentsMD: agents}, Stdout: &strings.Builder{}})
	if got := l2.buildSystem(); got != "# harness rules" {
		t.Fatalf("prompt-only wrong: %q", got)
	}
}

func TestRetryResetsPartialDeltas(t *testing.T) {
	// flakyLLM emits a partial reply, then emulates the client's retry:
	// onRetry must clear the loop's accumulation before the replay.
	ll := &flakyLLM{}
	var sb strings.Builder
	l := New(Deps{Cfg: testCfg(), Store: mustStore(t), Bash: &fakeBash{}, LLM: ll, Paths: Paths{}, Stdout: &sb})
	if code := l.Run(context.Background(), "x"); code != 0 {
		t.Fatalf("exit=%d out=%s", code, sb.String())
	}
	if !strings.Contains(sb.String(), " retry: 1/3 ") {
		t.Fatalf("retry line missing: %q", sb.String())
	}
	// stdout keeps already-flushed partials (append-only stream); what
	// matters is that accumulation and events hold only the replay
	ev := l.store.Events()[1]
	if ev.Text != "answer" {
		t.Fatalf("event text: %q", ev.Text)
	}
	msgs := l.project(2)
	lastAssistant := ""
	for _, m := range msgs {
		if m.Role == "assistant" {
			lastAssistant = m.Content
		}
	}
	if lastAssistant != "answer" {
		t.Fatalf("projected assistant content: %q", lastAssistant)
	}
}

// flakyLLM emulates the client's full-attempt retry inside one Stream
// call: partial deltas, onRetry, then the clean replay.
type flakyLLM struct{}

func (f *flakyLLM) Stream(_ context.Context, _ llm.Request, emit func(llm.Delta) error, onRetry func(int, error)) (llm.Usage, error) {
	_ = emit(llm.Delta{Text: "half \n\n"})
	if onRetry != nil {
		onRetry(1, fmt.Errorf("mid-stream boom"))
	}
	_ = emit(llm.Delta{Text: "\u2060"}) // noise after retry: must be trimmed too
	_ = emit(llm.Delta{Text: "answer"})
	_ = emit(llm.Delta{Finish: "stop"})
	return llm.Usage{Input: 5, Output: 2}, nil
}

func mustStore(t *testing.T) *session.Store {
	t.Helper()
	st, err := session.Open(filepath.Join(t.TempDir(), "s.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return st
}

func evTypes(evs []session.Event) []string {
	out := make([]string, len(evs))
	for i, e := range evs {
		out[i] = e.Type
	}
	return out
}
