package session

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// seedSessions creates the sessions dir with the given session ids.
func seedSessions(t *testing.T, root string, ids ...string) string {
	t.Helper()
	dir := filepath.Join(root, "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, id := range ids {
		if err := os.WriteFile(filepath.Join(dir, id+".jsonl"), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestStartOrResumeFresh(t *testing.T) {
	root := t.TempDir()
	path, id, err := StartOrResume(root, "")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(path, filepath.Join("sessions", id+".jsonl")) {
		t.Fatalf("path layout wrong: %s", path)
	}
	if len(id) != 36 || id[14] != '7' {
		t.Fatalf("session id is not uuidv7: %q", id)
	}
	// the log file itself is created by Open
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
}

func TestStartOrResumeLast(t *testing.T) {
	root := t.TempDir()
	seedSessions(t, root,
		"0190aaaa-0000-7000-8000-000000000001",
		"0190bbbb-0000-7000-8000-000000000002", // newer uuid7
	)
	_, id, err := StartOrResume(root, "last")
	if err != nil {
		t.Fatal(err)
	}
	if id != "0190bbbb-0000-7000-8000-000000000002" {
		t.Fatalf("last resolved to %q", id)
	}
}

func TestStartOrResumeByPrefix(t *testing.T) {
	root := t.TempDir()
	full := "0190aaaa-0000-7000-8000-000000000001"
	seedSessions(t, root, full, "0190cccc-0000-7000-8000-000000000003")
	for _, r := range []string{full, "0190aaaa-0000-7000-8000-0000000000", "0190aaaa"} {
		_, id, err := StartOrResume(root, r)
		if err != nil || id != full {
			t.Fatalf("resume %q: id=%q err=%v", r, id, err)
		}
	}
}

func TestStartOrResumeAmbiguous(t *testing.T) {
	root := t.TempDir()
	seedSessions(t, root,
		"0190aaaa-0000-7000-8000-000000000001",
		"0190aaaa-0000-7000-8000-000000000002",
	)
	_, _, err := StartOrResume(root, "0190aaaa")
	if err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("want ambiguous error, got %v", err)
	}
}

func TestStartOrResumeNotFoundAndEmpty(t *testing.T) {
	root := t.TempDir()
	// no dir at all: "last" reports no sessions
	if _, _, err := StartOrResume(root, "last"); err == nil || !strings.Contains(err.Error(), "no sessions") {
		t.Fatalf("empty root: %v", err)
	}
	seedSessions(t, root) // dir exists, empty
	if _, _, err := StartOrResume(root, "0190dead"); err == nil || !strings.Contains(err.Error(), "no session matches") {
		t.Fatalf("missing: %v", err)
	}
}
