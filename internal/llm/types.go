// Package llm is an OpenAI-compatible chat-completions streaming client.
package llm

import "strconv"

// Wire structs. Field declaration order is the JSON field order:
// serialization must be byte-stable (KV-cache requirement).
// No map[string]any anywhere in wire structs.

// Function is a tool function name + arguments blob.
type Function struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCall is one assistant tool invocation.
type ToolCall struct {
	ID       string   `json:"id"`
	Type     string   `json:"type"`
	Function Function `json:"function"`
}

// Message is one chat message on the wire. Content is always serialized
// ("" for tool-call-only assistants — some OpenAI-compatible backends
// reject a missing content key).
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// ToolFunc is a static tool definition: name + JSON schema.
type ToolFunc struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
}

// Tool is the tools[] entry.
type Tool struct {
	Type     string   `json:"type"`
	Function ToolFunc `json:"function"`
}

// StreamOptions asks the endpoint to include usage in the final chunk.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// Request is one chat-completions request.
type Request struct {
	Model           string         `json:"model"`
	Messages        []Message      `json:"messages"`
	Tools           []Tool         `json:"tools,omitempty"`
	Stream          bool           `json:"stream"`
	StreamOptions   *StreamOptions `json:"stream_options,omitempty"`
	MaxTokens       int            `json:"max_tokens,omitempty"`
	ReasoningEffort string         `json:"reasoning_effort,omitempty"`
}

// Delta is one streamed fragment delivered to the consumer.
type Delta struct {
	Text          string
	Reasoning     string
	ToolIndex     int
	ToolID        string // set once when the tool call starts
	ToolName      string // set once when the tool call starts
	ToolArgsDelta string
	Finish        string // finish_reason, set on the final delta
}

// Usage is normalized token accounting for one model call.
type Usage struct {
	Input     int
	Cached    int
	Output    int
	Reasoning int
}

// Failure is a typed model-call failure.
type Failure struct {
	Status int
	Msg    string
}

func (f *Failure) Error() string {
	if f.Status != 0 {
		return "HTTP " + strconv.Itoa(f.Status) + ": " + f.Msg
	}
	return f.Msg
}
