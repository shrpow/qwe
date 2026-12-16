package sandbox

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newBash(t *testing.T) *Bash {
	t.Helper()
	dir := t.TempDir()
	return New(filepath.Join(dir, "trace"), dir, 30)
}

func TestEchoExitZeroAndOutput(t *testing.T) {
	b := newBash(t)
	res, err := b.Run(context.Background(), "echo hello", 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 0 || res.Killed {
		t.Fatalf("exit=%d killed=%v", res.ExitCode, res.Killed)
	}
	if !strings.Contains(string(res.Output), "hello") {
		t.Fatalf("output: %q", res.Output)
	}
	if res.Duration <= 0 {
		t.Fatal("duration not measured")
	}
}

func TestNonZeroExitPreserved(t *testing.T) {
	b := newBash(t)
	res, err := b.Run(context.Background(), "echo boom >&2; exit 3", 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 3 {
		t.Fatalf("exit=%d, want 3", res.ExitCode)
	}
	if !strings.Contains(string(res.Output), "boom") {
		t.Fatalf("stderr not merged: %q", res.Output)
	}
}

func TestTimeoutKillsProcessGroup(t *testing.T) {
	b := newBash(t)
	start := time.Now()
	// children in the same group; only a group kill stops them all
	res, err := b.Run(context.Background(), "sleep 100 & sleep 101 & wait", 500*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Killed || res.ExitCode != -1 {
		t.Fatalf("killed=%v exit=%d", res.Killed, res.ExitCode)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("kill took too long: %v (group kill failed?)", d)
	}
}

func TestTraceAlwaysWritten(t *testing.T) {
	b := newBash(t)
	res, err := b.Run(context.Background(), "echo traced", 0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(res.TracePath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "traced") {
		t.Fatalf("trace content: %q", raw)
	}
	if filepath.Dir(res.TracePath) != b.traceDir || !strings.HasSuffix(res.TracePath, ".out") {
		t.Fatalf("trace path: %s", res.TracePath)
	}
}

func TestTimeoutTraceHasPartialOutput(t *testing.T) {
	b := newBash(t)
	// 3s window: still fast, but robust to slow CI/machines (bash -lc startup)
	res, err := b.Run(context.Background(), "echo partial; sleep 100", 3*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Killed {
		t.Fatal("not killed")
	}
	raw, _ := os.ReadFile(res.TracePath)
	if !strings.Contains(string(raw), "partial") {
		t.Fatalf("partial output lost: %q", raw)
	}
}

func TestStdinClosed(t *testing.T) {
	b := newBash(t)
	// stdin must be /dev/null: read hits EOF immediately instead of blocking
	res, err := b.Run(context.Background(), `if read x; then echo "read:$x"; else echo "read:EOF"; fi`, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if res.Killed || strings.Contains(string(res.Output), "read:$x") {
		t.Fatalf("stdin not closed: killed=%v out=%q", res.Killed, res.Output)
	}
	if !strings.Contains(string(res.Output), "read:EOF") {
		t.Fatalf("stdin not EOF: %q", res.Output)
	}
}

func TestCancelKillsGroup(t *testing.T) {
	b := newBash(t)
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(200 * time.Millisecond)
		cancel()
	}()
	start := time.Now()
	res, err := b.Run(ctx, "sleep 100", 0)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Killed || res.ExitCode != -1 {
		t.Fatalf("killed=%v exit=%d", res.Killed, res.ExitCode)
	}
	if time.Since(start) > 5*time.Second {
		t.Fatal("cancel did not kill promptly")
	}
}

func TestDefaultTimeoutUsed(t *testing.T) {
	b := New(filepath.Join(t.TempDir(), "trace"), t.TempDir(), 1)
	start := time.Now()
	res, err := b.Run(context.Background(), "sleep 100", 0)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Killed || time.Since(start) > 5*time.Second {
		t.Fatalf("default timeout not applied: killed=%v elapsed=%v", res.Killed, time.Since(start))
	}
}
