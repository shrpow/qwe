package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestRequestReasoningEffortSerialization(t *testing.T) {
	b, err := json.Marshal(Request{Model: "m", ReasoningEffort: "medium"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"reasoning_effort":"medium"`) {
		t.Fatalf("effort missing: %s", b)
	}
	b, err = json.Marshal(Request{Model: "m", ReasoningEffort: ""})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "reasoning_effort") {
		t.Fatalf("empty effort must be omitted: %s", b)
	}
}

func TestMessageContentAlwaysSerialized(t *testing.T) {
	// tool-call-only assistant: content must be present as "" (some
	// OpenAI-compatible backends reject a missing content key)
	b, err := json.Marshal(Message{Role: "assistant", ToolCalls: []ToolCall{{
		ID: "c1", Type: "function", Function: Function{Name: "bash", Arguments: "{}"},
	}}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"content":""`) {
		t.Fatalf("content key missing: %s", b)
	}
	if strings.Contains(string(b), "reasoning") {
		t.Fatalf("reasoning must never be on the wire: %s", b)
	}
}
