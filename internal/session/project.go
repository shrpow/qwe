package session

import ()

// Message is one projected wire message. Structurally identical to the
// LLM wire message; loop converts slice-to-slice. Reasoning is never
// projected: it stays in the event log for the human, not in the dialog.
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// ToolCall mirrors the wire tool_call inside an assistant message.
type ToolCall struct {
	ID       string   `json:"id"`
	Type     string   `json:"type"`
	Function ToolFunc `json:"function"`
}

// ToolFunc is the function payload of a ToolCall.
type ToolFunc struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ProjectInput is the full deterministic input of Project.
type ProjectInput struct {
	Events           []Event
	System           string // static system prefix (loop assembles it)
	InlineMaxBytes   int
	KeepRecentTokens int
	KeepRecentTurns  int
}

// Projection is the result of projecting the event log.
type Projection struct {
	Messages []Message
}

const offloadMarker = "[Output offloaded -> .qwe/traces/%s]"

// Project deterministically converts the event log into wire messages.
// Identical inputs produce byte-identical serializations.
func Project(in ProjectInput) Projection {
	masked := maskedSet(in.Events)
	msgs := make([]Message, 0, len(in.Events)+2)
	if in.System != "" {
		msgs = append(msgs, Message{Role: "system", Content: in.System})
	}

	var pendingCalls []ToolCall
	var pendText string
	var hasPend bool
	flushAssistant := func() {
		if !hasPend && len(pendingCalls) == 0 {
			return
		}
		msgs = append(msgs, Message{
			Role: "assistant", Content: pendText,
			ToolCalls: pendingCalls,
		})
		hasPend, pendText, pendingCalls = false, "", nil
	}

	for _, ev := range in.Events {
		switch ev.Type {
		case TypeUserPrompt:
			flushAssistant()
			msgs = append(msgs, Message{Role: "user", Content: ev.Text})
		case TypeAssistantMessage:
			flushAssistant()
			pendText, hasPend = ev.Text, true
		case TypeToolCall:
			hasPend = true // assistant group opens even without text
			pendingCalls = append(pendingCalls, ToolCall{
				ID:       ev.CallID,
				Type:     "function",
				Function: ToolFunc{Name: ev.Name, Arguments: ev.Arguments},
			})
		case TypeToolExec:
			flushAssistant()
			msgs = append(msgs, Message{
				Role:       "tool",
				ToolCallID: ev.CallID,
				Content:    toolContent(ev, masked),
			})
		case TypeError:
			flushAssistant()
			msgs = append(msgs, Message{Role: "user", Content: "[harness] " + ev.Text})
		case TypeBatchMasked:
			// logged truth only; never projected
		}
	}
	flushAssistant()

	// end of history; there is no dynamic tail message.
	return Projection{Messages: msgs}
}

// toolContent renders a tool_exec for the model. Bodies are bounded inline
// views (middle-truncated at write time); masking swaps a body for the
// offload marker; failed outputs are never masked.
func toolContent(ev Event, masked map[string]bool) string {
	if ev.Exit() != 0 {
		return ev.Output
	}
	if masked[ev.ID] {
		return offloadMarkerText(ev.Trace)
	}
	if ev.Inlined {
		return ev.Output
	}
	return offloadMarkerText(ev.Trace)
}

func offloadMarkerText(trace string) string {
	if trace == "" {
		return "[Output offloaded]"
	}
	return "[Output offloaded -> .qwe/traces/" + trace + "]"
}

func maskedSet(events []Event) map[string]bool {
	set := map[string]bool{}
	for _, ev := range events {
		if ev.Type == TypeBatchMasked {
			for _, id := range ev.Masked {
				set[id] = true
			}
		}
	}
	return set
}

// EstimateTokens applies the chars/4 token estimator.
func EstimateTokens(s string) int { return len(s) / 4 }

// MaskCandidates returns tool_exec events eligible for batch masking:
// successful, projecting a body larger than inlineMax (bounded views are
// never re-masked), not yet masked, and outside the dual-threshold recent
// window (token distance > keepRecentTokens OR age > keepRecentTurns).
func MaskCandidates(events []Event, inlineMax, keepRecentTokens, keepRecentTurns, turnNow int) []Event {
	masked := maskedSet(events)
	var out []Event
	for i, ev := range events {
		if ev.Type != TypeToolExec || masked[ev.ID] || ev.Exit() != 0 {
			continue
		}
		if len(ev.Output) <= inlineMax || ev.Trace == "" {
			continue
		}
		if tokenDistance(events[i+1:]) > keepRecentTokens ||
			(turnNow-ev.Turn) > keepRecentTurns {
			out = append(out, ev)
		}
	}
	return out
}

// tokenDistance sums chars/4 over the projected content of the given
// trailing events, exactly as the model sees it (markers included).
func tokenDistance(events []Event) int {
	masked := maskedSet(events)
	n := 0
	for _, ev := range events {
		switch ev.Type {
		case TypeUserPrompt, TypeAssistantMessage, TypeError:
			n += len(ev.Text) // reasoning is not sent to the model
		case TypeToolCall:
			n += len(ev.Arguments) + len(ev.Name) + 32
		case TypeToolExec:
			n += len(toolContent(ev, masked)) + 32
		}
	}
	return n / 4
}
