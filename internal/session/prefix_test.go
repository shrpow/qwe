package session

import (
	"reflect"
	"strings"
	"testing"
)

// TestPrefixByteStableAcrossTurns locks the cache contract: between maskings
// the whole projected message array is byte-identical as events append; a
// masking batch changes exactly one slot once, then it stabilizes again.
func TestPrefixByteStableAcrossTurns(t *testing.T) {
	sys := "STATIC SYSTEM"
	var evs []Event
	project := func() []Message {
		p := Project(ProjectInput{
			Events: evs, System: sys,
			InlineMaxBytes: 2048, KeepRecentTokens: 16000, KeepRecentTurns: 8,
		})
		return p.Messages
	}
	eq := func(a, b Message) bool { return reflect.DeepEqual(a, b) }

	// turn 1: prompt, reply, call, small exec
	exec1 := NewToolExec(1, "c1", 0, 1, false, 100, "t1.out", true, "out1")
	evs = append(evs, NewUserPrompt(1, "do it"), NewAssistantMessage(1, "", "", nil),
		NewToolCall(1, "c1", "bash", `{"command":"ls"}`), exec1)
	m1 := project()

	// turn 2: appends only -> the whole array must grow, prefix byte-identical
	evs = append(evs, NewUserPrompt(2, "more"), NewAssistantMessage(2, "final", "", nil))
	m2 := project()
	if len(m2) != len(m1)+2 {
		t.Fatalf("len %d -> %d", len(m1), len(m2))
	}
	for i := 0; i < len(m1); i++ {
		if !eq(m1[i], m2[i]) {
			t.Fatalf("prefix broke at msg %d after append:\n%+v\n%+v", i, m1[i], m2[i])
		}
	}

	// masking batch: only the masked slot may change, once
	var execID string
	for _, ev := range evs {
		if ev.Type == TypeToolExec {
			execID = ev.ID
		}
	}
	evs = append(evs, NewBatchMasked(5, []string{execID}))
	m3 := project()
	slot := -1
	for i, m := range m2 {
		if m.ToolCallID == "c1" {
			slot = i
		}
	}
	if slot < 0 {
		t.Fatal("tool msg not found")
	}
	for i := 0; i < len(m3); i++ {
		if i == slot {
			continue
		}
		if !eq(m2[i], m3[i]) {
			t.Fatalf("masking changed unrelated slot %d:\n%+v\n%+v", i, m2[i], m3[i])
		}
	}
	if !strings.Contains(m3[slot].Content, "[Output offloaded") {
		t.Fatalf("masked slot lacks marker: %q", m3[slot].Content)
	}

	// turn 3: stable again on the new prefix
	evs = append(evs, NewUserPrompt(3, "next"), NewAssistantMessage(3, "ok", "", nil))
	m4 := project()
	for i := 0; i < len(m3); i++ {
		if !eq(m3[i], m4[i]) {
			t.Fatalf("post-mask prefix not stable at %d:\n%+v\n%+v", i, m3[i], m4[i])
		}
	}
}
