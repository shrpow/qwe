package session

import "fmt"

// MiddleTruncate shortens text to at most limit bytes, keeping the head and
// tail and replacing the middle with an elision note that names the full copy.
// The note is budgeted inside the limit, so the result is idempotent:
// truncating an already-truncated view is a no-op.
func MiddleTruncate(text string, limit int, fullPath string) string {
	if limit <= 0 || len(text) <= limit {
		return text
	}
	where := ""
	if fullPath != "" {
		where = "; full output: " + fullPath
	}
	note := func(removed int) string {
		return fmt.Sprintf("\n…[%d bytes truncated%s]…\n", removed, where)
	}
	// budget the worst-case note so the final body always fits the limit
	worst := note(len(text))
	head := (limit - len(worst)) / 2
	if head < 0 {
		head = 0
	}
	tail := limit - head - len(worst)
	if tail < 0 {
		tail = 0
	}
	removed := len(text) - head - tail
	return text[:head] + note(removed) + text[len(text)-tail:]
}
