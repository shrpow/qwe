// Package loop is the only orchestrator: the ReAct turn loop.
package loop

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"strings"
	"time"
	"unicode"

	"qwe/internal/config"
	"qwe/internal/llm"
	"qwe/internal/sandbox"
	"qwe/internal/session"
)

// LLM streams one model call.
type LLM interface {
	Stream(ctx context.Context, req llm.Request, emit func(llm.Delta) error,
		onRetry func(attempt int, err error)) (llm.Usage, error)
}

// Sandbox runs one command; command failure is data, not error.
type Sandbox interface {
	Run(ctx context.Context, command string, timeout time.Duration) (sandbox.Result, error)
}

// Store is the append-only event log.
type Store interface {
	Events() []session.Event
	Append(ev session.Event) error
	Repair() ([]session.Event, error)
}

// Paths points at the prompt files the static system prefix reads.
type Paths struct {
	PromptMD string // .qwe/prompt.md (harness contract)
	AgentsMD string // ./AGENTS.md (repo instructions, optional)
}

// Deps is the full dependency injection set, wired in main.
type Deps struct {
	Cfg    config.Config
	Store  Store
	Bash   Sandbox
	LLM    LLM
	Tools  []llm.Tool
	Paths  Paths
	Stdout io.Writer
}

// Loop owns one agent session.
type Loop struct {
	cfg    config.Config
	store  Store
	bash   Sandbox
	llm    LLM
	tools  []llm.Tool
	paths  Paths
	out    *bufio.Writer
	system string
}

// New builds a loop. Does not touch the log.
func New(d Deps) *Loop {
	out := d.Stdout
	if out == nil {
		out = os.Stdout
	}
	return &Loop{
		cfg: d.Cfg, store: d.Store, bash: d.Bash, llm: d.LLM,
		tools: d.Tools, paths: d.Paths, out: bufio.NewWriter(out),
	}
}

// ts is the local ISO timestamp prefixing every CLI line.
func ts() string { return time.Now().Format("2006-01-02T15:04:05") }

// Line writes one uniform CLI line: "<ts> <verb>: <content>".
func Line(out io.Writer, verb, content string) {
	fmt.Fprintf(out, "%s %s: %s\n", ts(), verb, content)
}

// Run executes the task to completion (final reply or fatal error).
// Exit code: 0 = done, 1 = error.
func (l *Loop) Run(ctx context.Context, task string) int {
	defer l.out.Flush()
	if _, err := l.store.Repair(); err != nil {
		Line(l.out, "error", "repair failed: "+err.Error())
		return 1
	}
	l.system = l.buildSystem()

	turn := 0
	for _, ev := range l.store.Events() {
		if ev.Turn > turn {
			turn = ev.Turn
		}
	}
	turn++
	if task != "" {
		l.append(session.NewUserPrompt(turn, task))
	}

	empty := 0
	for {
		select {
		case <-ctx.Done():
			l.append(session.NewError(turn, "interrupted"))
			return 1
		default:
		}

		text, reasoning, calls, usage, err := l.turn(ctx, turn)
		if err != nil {
			l.append(session.NewError(turn, err.Error()))
			Line(l.out, "error", err.Error())
			return 1
		}

		if text == "" && reasoning == "" && len(calls) == 0 {
			// empty-reply guard: retry, never pollute the log
			empty++
			if empty >= 3 {
				const msg = "empty model reply 3 times in a row"
				l.append(session.NewError(turn, msg))
				Line(l.out, "error", msg)
				return 1
			}
			continue
		}
		empty = 0

		l.append(session.NewAssistantMessage(turn, text, reasoning, &session.Usage{
			InputTokens: usage.Input, CachedTokens: usage.Cached,
			OutputTokens: usage.Output, ReasoningTokens: usage.Reasoning,
		}))
		for _, c := range calls {
			l.append(session.NewToolCall(turn, c.ID, c.Function.Name, c.Function.Arguments))
		}

		if len(calls) == 0 {
			l.metrics(usage)
			return 0 // final answer
		}

		l.execCalls(ctx, turn, calls)
		l.maskBatch(turn)
		l.metrics(usage)
		turn++
	}
}

// isInvisibleOrSpace reports runes that are pure noise at either edge of
// a streamed reply: whitespace and format/invisible code points (U+2060
// WORD JOINER etc., Unicode class Cf). Leading ones are cut on the first
// text delta, trailing ones are held back and discarded at stream end.
func isInvisibleOrSpace(r rune) bool {
	return unicode.IsSpace(r) || unicode.Is(unicode.Cf, r)
}

// turn performs one model call: projection, stream, assembly.
func (l *Loop) turn(ctx context.Context, turn int) (string, string, []llm.ToolCall, llm.Usage, error) {
	msgs := l.project(turn)
	req := llm.Request{
		Model:           l.cfg.Model,
		Messages:        msgs,
		Tools:           l.tools,
		MaxTokens:       l.cfg.OutputTokenLimit,
		ReasoningEffort: l.cfg.Effort(),
	}

	var text, reasoning strings.Builder
	var calls []llm.ToolCall
	answerStarted := false
	// tail holds back trailing invisible/space runes of the streamed reply:
	// only the trimmed middle is emitted (to the canvas and the journal);
	// the tail itself is discarded when the stream ends.
	tail := ""
	// stream segments: the "<ts> <verb>: " prefix is written once, deltas
	// then flow as plain canvas; a new kind closes the previous segment.
	seg := ""
	closeSeg := func() {
		if seg != "" {
			l.out.WriteString("\n")
			seg = ""
		}
	}
	openSeg := func(kind string) {
		if seg == kind {
			return
		}
		closeSeg()
		fmt.Fprintf(l.out, "%s %s: ", ts(), kind)
		seg = kind
	}
	onRetry := func(attempt int, err error) {
		text.Reset()
		reasoning.Reset()
		calls = nil // full-attempt retry: discard the partial reply
		answerStarted = false
		tail = ""
		closeSeg()
		Line(l.out, "retry", fmt.Sprintf("%d/%d %v", attempt, l.cfg.MaxRetries, err))
		l.out.Flush()
	}
	usage, err := l.llm.Stream(ctx, req, func(d llm.Delta) error {
		if d.Reasoning != "" {
			reasoning.WriteString(d.Reasoning)
			openSeg("thought")
			l.out.WriteString(d.Reasoning)
			l.out.Flush()
		}
		if d.Text != "" {
			t := d.Text
			if !answerStarted {
				t = strings.TrimLeftFunc(t, isInvisibleOrSpace)
				if t == "" {
					return nil // whole delta was leading noise: no answer line
				}
				answerStarted = true
			}
			// hold back the trailing run: it may still get non-noise
			// continuations from later deltas, so emit only up to the
			// last visible rune; interior whitespace passes unchanged.
			t = tail + t
			trimmed := strings.TrimRightFunc(t, isInvisibleOrSpace)
			tail = t[len(trimmed):]
			if trimmed != "" {
				text.WriteString(trimmed)
				openSeg("answer")
				l.out.WriteString(trimmed)
				l.out.Flush()
			}
		}
		for len(calls) <= d.ToolIndex {
			calls = append(calls, llm.ToolCall{Type: "function"})
		}
		c := &calls[d.ToolIndex]
		if d.ToolID != "" && c.ID == "" {
			c.ID = d.ToolID
		}
		if d.ToolName != "" && c.Function.Name == "" {
			c.Function.Name = d.ToolName
		}
		c.Function.Arguments += d.ToolArgsDelta
		return nil
	}, onRetry)
	closeSeg()
	// the held-back tail is dropped here on purpose: trailing noise is not
	// part of the reply, so it never reaches the canvas or the journal.
	if err != nil {
		return "", "", nil, usage, fmt.Errorf("model call failed: %w", err)
	}
	if len(calls) > 0 && calls[0].ID == "" && calls[0].Function.Name == "" {
		calls = nil // deltas announced indexes but never delivered calls
	}
	return text.String(), reasoning.String(), calls, usage, nil
}

// project assembles the full message array (system + history).
func (l *Loop) project(turn int) []llm.Message {
	p := session.Project(session.ProjectInput{
		Events:           l.store.Events(),
		System:           l.system,
		InlineMaxBytes:   l.cfg.InlineOutputMaxBytes,
		KeepRecentTokens: l.cfg.KeepRecentTokens,
		KeepRecentTurns:  l.cfg.KeepRecentTurns,
	})
	out := make([]llm.Message, len(p.Messages))
	for i, m := range p.Messages {
		out[i] = llm.Message{
			Role: m.Role, Content: m.Content,
			ToolCalls: toWire(m.ToolCalls), ToolCallID: m.ToolCallID,
		}
	}
	return out
}

func toWire(tcs []session.ToolCall) []llm.ToolCall {
	if len(tcs) == 0 {
		return nil
	}
	out := make([]llm.ToolCall, len(tcs))
	for i, tc := range tcs {
		out[i] = llm.ToolCall{
			ID: tc.ID, Type: tc.Type,
			Function: llm.Function{Name: tc.Function.Name, Arguments: tc.Function.Arguments},
		}
	}
	return out
}

// execCalls runs tool calls sequentially; every failure is text back.
func (l *Loop) execCalls(ctx context.Context, turn int, calls []llm.ToolCall) {
	for _, c := range calls {
		command, ok := parseCommand(c.Function.Arguments)
		if !ok {
			l.append(session.NewToolExec(turn, c.ID, 1, 0, false, 0, "", true,
				"[harness] invalid tool arguments"))
			continue
		}
		res, err := l.bash.Run(ctx, command, time.Duration(l.cfg.CommandTimeoutSec)*time.Second)
		if err != nil {
			l.append(session.NewToolExec(turn, c.ID, 1, 0, false, 0, "", true,
				"[harness] sandbox failure: "+err.Error()))
			continue
		}
		trace := filepath.Base(res.TracePath)
		// Fresh outputs stay visible to the model up to FullOutputMaxBytes;
		// bigger ones get a bounded head+tail view (full text in the trace
		// file). Masking later collapses big bodies to markers.
		output := string(res.Output)
		if len(output) > l.cfg.FullOutputMaxBytes {
			output = session.MiddleTruncate(output, l.cfg.InlineOutputMaxBytes,
				".qwe/traces/"+trace)
		}
		l.append(session.NewToolExec(turn, c.ID, res.ExitCode, res.Duration.Milliseconds(),
			res.Killed, int64(len(res.Output)), trace, true, output))
		if res.Killed {
			Line(l.out, "bash", fmt.Sprintf("%s [killed after %ds timeout]",
				command, l.cfg.CommandTimeoutSec))
		} else {
			Line(l.out, "bash", fmt.Sprintf("%s [exit %d, %.1fs]",
				command, res.ExitCode, res.Duration.Seconds()))
		}
		l.out.Flush()
	}
}

// maskBatch appends a batch_masked event every mask_batch_turns turns.
func (l *Loop) maskBatch(turn int) {
	if turn%l.cfg.MaskBatchTurns != 0 {
		return
	}
	cands := session.MaskCandidates(l.store.Events(),
		l.cfg.InlineOutputMaxBytes, l.cfg.KeepRecentTokens, l.cfg.KeepRecentTurns, turn)
	if len(cands) == 0 {
		return
	}
	ids := make([]string, len(cands))
	for i, c := range cands {
		ids[i] = c.ID
	}
	l.append(session.NewBatchMasked(turn, ids))
}

// metrics prints the per-turn accounting line.
func (l *Loop) metrics(u llm.Usage) {
	total := 0
	for _, ev := range l.store.Events() {
		if ev.Usage != nil {
			total += ev.Usage.InputTokens + ev.Usage.OutputTokens
		}
	}
	rate := 0.0
	if u.Input > 0 {
		rate = float64(u.Cached) / float64(u.Input) * 100
	}
	util := 0.0
	if l.cfg.ContextLimit > 0 {
		util = float64(u.Input) / float64(l.cfg.ContextLimit) * 100
	}
	Line(l.out, "metrics", fmt.Sprintf(
		"cache_hit_tokens %d cache_hit_rate %.1f%% input_tokens %d output_tokens %d total_session_tokens %d context_utilization %.1f%% (%d/%d)",
		u.Cached, rate, u.Input, u.Output, total, util, u.Input, l.cfg.ContextLimit))
	l.out.Flush()
}

func (l *Loop) append(ev session.Event) {
	if err := l.store.Append(ev); err != nil {
		fmt.Fprintln(l.out, "harness: log append failed:", err)
	}
}

// buildSystem assembles the static prefix: .qwe/prompt.md, then ./AGENTS.md
// immediately after (both optional, joined with a blank line).
func (l *Loop) buildSystem() string {
	var b strings.Builder
	if md := readTrimmed(l.paths.PromptMD); md != "" {
		b.WriteString(md)
		b.WriteString("\n")
	}
	if agents := readTrimmed(l.paths.AgentsMD); agents != "" {
		b.WriteString("\n")
		b.WriteString(agents)
		b.WriteString("\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func readTrimmed(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimRight(string(data), "\n")
}

// parseCommand extracts the "command" field from tool arguments.
func parseCommand(args string) (string, bool) {
	var m struct {
		Command string `json:"command"`
	}
	if err := json.Unmarshal([]byte(args), &m); err != nil || m.Command == "" {
		return "", false
	}
	return m.Command, true
}
