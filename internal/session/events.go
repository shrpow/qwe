// Package session owns the append-only per-session event logs
// (.qwe/sessions/<uuid7>.jsonl) and the deterministic projection of
// events into wire messages.
package session

// Event types.
const (
	TypeUserPrompt       = "user_prompt"
	TypeAssistantMessage = "assistant_message"
	TypeToolCall         = "tool_call"
	TypeToolExec         = "tool_exec"
	TypeBatchMasked      = "batch_masked"
	TypeError            = "error"
)

// Usage is real API token accounting for one model call.
type Usage struct {
	InputTokens     int `json:"input_tokens"`
	CachedTokens    int `json:"cached_tokens"`
	OutputTokens    int `json:"output_tokens"`
	ReasoningTokens int `json:"reasoning_tokens"`
}

// SchemaVersion is the event schema version stamped on every appended
// event and validated on load; logs with a foreign version are rejected.
const SchemaVersion = 1

// Event is one JSONL line in the session log. Field declaration order is
// the JSON field order: the serialization must be byte-stable.
// Payload fields are populated according to Type.
type Event struct {
	V    int     `json:"v"`
	ID   string  `json:"id"`
	TS   float64 `json:"ts"`
	Turn int     `json:"turn"`
	Type string  `json:"type"`

	// user_prompt, assistant_message, error
	Text string `json:"text,omitempty"`
	// assistant_message
	Reasoning string `json:"reasoning,omitempty"`
	Usage     *Usage `json:"usage,omitempty"`
	// tool_call
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	// tool_exec
	ExitCode   *int   `json:"exit_code,omitempty"`
	DurationMS *int64 `json:"duration_ms,omitempty"`
	Killed     bool   `json:"killed,omitempty"`
	Bytes      int64  `json:"bytes,omitempty"`
	Trace      string `json:"trace,omitempty"`
	Inlined    bool   `json:"inlined,omitempty"`
	Output     string `json:"output,omitempty"`
	// batch_masked
	Masked []string `json:"masked,omitempty"`
}

// Exit returns the event exit code (0 when unset).
func (e *Event) Exit() int {
	if e.ExitCode == nil {
		return 0
	}
	return *e.ExitCode
}

// NewUserPrompt builds a user_prompt event.
func NewUserPrompt(turn int, text string) Event {
	return Event{Turn: turn, Type: TypeUserPrompt, Text: text}
}

// NewAssistantMessage builds an assistant_message event.
func NewAssistantMessage(turn int, text, reasoning string, usage *Usage) Event {
	return Event{Turn: turn, Type: TypeAssistantMessage, Text: text, Reasoning: reasoning, Usage: usage}
}

// NewToolCall builds a tool_call event.
func NewToolCall(turn int, callID, name, args string) Event {
	return Event{Turn: turn, Type: TypeToolCall, CallID: callID, Name: name, Arguments: args}
}

// NewToolExec builds a tool_exec event.
func NewToolExec(turn int, callID string, exitCode int, durationMS int64, killed bool, bytes int64, trace string, inlined bool, output string) Event {
	return Event{
		Turn: turn, Type: TypeToolExec, CallID: callID,
		ExitCode: &exitCode, DurationMS: &durationMS, Killed: killed,
		Bytes: bytes, Trace: trace, Inlined: inlined, Output: output,
	}
}

// NewBatchMasked builds a batch_masked event.
func NewBatchMasked(turn int, ids []string) Event {
	return Event{Turn: turn, Type: TypeBatchMasked, Masked: ids}
}

// NewError builds an error event.
func NewError(turn int, text string) Event {
	return Event{Turn: turn, Type: TypeError, Text: text}
}
