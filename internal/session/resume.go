package session

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"uuid"
)

// StartOrResume resolves the session log path inside qweDir (usually
// .qwe). resume selects the mode:
//   - ""     -> fresh session with a new UUIDv7
//   - "last" -> the most recent session in qweDir/sessions
//   - else   -> prefix or full UUID match; ambiguous or missing is an error
//
// It returns the log file path and the session id (file base name).
func StartOrResume(qweDir, resume string) (path, id string, err error) {
	dir := filepath.Join(qweDir, "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", "", fmt.Errorf("session: %w", err)
	}
	if resume == "" {
		id = uuid.NewV7().String()
		return filepath.Join(dir, id+".jsonl"), id, nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", "", fmt.Errorf("session: %w", err)
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl") {
			continue
		}
		names = append(names, strings.TrimSuffix(e.Name(), ".jsonl"))
	}
	if resume == "last" {
		if len(names) == 0 {
			return "", "", fmt.Errorf("session: no sessions to resume in %s", dir)
		}
		for _, n := range names { // UUIDv7 names sort by creation time
			if n > id {
				id = n
			}
		}
		return filepath.Join(dir, id+".jsonl"), id, nil
	}
	var matches []string
	for _, n := range names {
		if n == resume || strings.HasPrefix(n, resume) {
			matches = append(matches, n)
		}
	}
	switch len(matches) {
	case 0:
		return "", "", fmt.Errorf("session: no session matches %q", resume)
	case 1:
		id = matches[0]
	default:
		return "", "", fmt.Errorf("session: ambiguous resume %q matches %d sessions", resume, len(matches))
	}
	return filepath.Join(dir, id+".jsonl"), id, nil
}
