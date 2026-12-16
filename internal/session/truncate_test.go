package session

import (
	"strings"
	"testing"
)

func TestMiddleTruncateShortTextUntouched(t *testing.T) {
	in := "hello\nworld\n"
	if got := MiddleTruncate(in, 2048, ".qwe/trace/x.out"); got != in {
		t.Fatalf("short text modified: %q", got)
	}
}

func TestMiddleTruncateBoundedWithHeadTailAndNote(t *testing.T) {
	in := strings.Repeat("A", 5000) + strings.Repeat("B", 5000)
	got := MiddleTruncate(in, 2048, ".qwe/trace/abc.out")
	if len(got) > 2048 {
		t.Fatalf("view exceeds limit: %d", len(got))
	}
	if !strings.HasPrefix(got, strings.Repeat("A", 900)) {
		t.Fatal("head missing")
	}
	if !strings.HasSuffix(got, strings.Repeat("B", 900)) {
		t.Fatal("tail missing")
	}
	if !strings.Contains(got, "bytes truncated; full output: .qwe/trace/abc.out") {
		t.Fatalf("elision note missing: %q", got[900:1000])
	}
}

func TestMiddleTruncateIdempotent(t *testing.T) {
	in := strings.Repeat("x", 10000)
	once := MiddleTruncate(in, 2048, ".qwe/trace/x.out")
	twice := MiddleTruncate(once, 2048, ".qwe/trace/x.out")
	if once != twice {
		t.Fatalf("not idempotent:\n%d vs %d", len(once), len(twice))
	}
}
