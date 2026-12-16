package session

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	// stdlib uuid (Go 1.27, RFC 9562)
	"uuid"
)

// Store is an append-only JSONL event log. All state is in struct
// values; there are no globals.
type Store struct {
	path   string
	f      *os.File
	events []Event
	lastID uuid.UUID
	seen   map[string]bool // call_ids that already have a tool_exec
}

// Open creates the parent dir if needed, loads existing events,
// and keeps the file open for appends. It does not mutate the log.
func Open(path string) (*Store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}
	s := &Store{path: path, seen: map[string]bool{}}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("session: %w", err)
	}
	s.f = f
	if err := s.load(); err != nil {
		f.Close()
		return nil, err
	}
	return s, nil
}

// Close releases the file handle.
func (s *Store) Close() error { return s.f.Close() }

func (s *Store) load() error {
	if _, err := s.f.Seek(0, 0); err != nil {
		return fmt.Errorf("session: %w", err)
	}
	sc := bufio.NewScanner(s.f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := sc.Bytes()
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var ev Event
		if err := json.Unmarshal(line, &ev); err != nil {
			return fmt.Errorf("session: corrupt log %s: %w", s.path, err)
		}
		if ev.V != SchemaVersion {
			return fmt.Errorf("session: %s: unsupported schema version %d (want %d)", s.path, ev.V, SchemaVersion)
		}
		s.events = append(s.events, ev)
		if ev.Type == TypeToolExec {
			s.seen[ev.CallID] = true
		}
	}
	return sc.Err()
}

// Events returns a copy of the full log in file order.
func (s *Store) Events() []Event {
	out := make([]Event, len(s.events))
	copy(out, s.events)
	return out
}

// Append stamps the event (ID, TS when empty), writes one JSON line,
// flushes and fsyncs. The write is a single Write call to an
// O_APPEND fd: atomic against crashes and other writers.
func (s *Store) Append(ev Event) error {
	if ev.V == 0 {
		ev.V = SchemaVersion
	}
	if ev.ID == "" {
		ev.ID = s.nextID()
	}
	if ev.TS == 0 {
		ev.TS = float64(time.Now().UnixNano()) / 1e9
	}
	line, err := json.Marshal(ev)
	if err != nil {
		return fmt.Errorf("session: marshal: %w", err)
	}
	line = append(line, '\n')
	if _, err := s.f.Write(line); err != nil {
		return fmt.Errorf("session: append: %w", err)
	}
	if err := s.f.Sync(); err != nil {
		return fmt.Errorf("session: sync: %w", err)
	}
	s.events = append(s.events, ev)
	if ev.Type == TypeToolExec {
		s.seen[ev.CallID] = true
	}
	return nil
}

// Repair scans the log and appends a synthetic tool_exec for every
// tool_call that has no matching tool_exec (crash / Ctrl-C recovery).
// Returns the events it appended.
func (s *Store) Repair() ([]Event, error) {
	var appended []Event
	for _, ev := range s.events {
		if ev.Type != TypeToolCall || s.seen[ev.CallID] {
			continue
		}
		syn := NewToolExec(ev.Turn, ev.CallID, -1, 0, false, 0, "", true,
			"[harness] no result: agent stopped before this call returned")
		if err := s.Append(syn); err != nil {
			return appended, err
		}
		appended = append(appended, syn)
	}
	return appended, nil
}

// nextID returns a strictly increasing UUIDv7 string within this store.
func (s *Store) nextID() string {
	id := uuid.NewV7()
	if s.lastID != (uuid.UUID{}) && bytes.Compare(id[:], s.lastID[:]) <= 0 {
		id = bump(s.lastID)
	}
	s.lastID = id
	return id.String()
}

// bump increments the 74 random bits (below the version nibble) of a
// UUIDv7, producing the next id at the same millisecond. Carry into
// the version nibble requires 2^74 increments: unreachable.
func bump(id uuid.UUID) uuid.UUID {
	out := id
	// treat bytes[6:] (low nibble of byte 6 through byte 15) as big-endian, +1
	for i := 15; i >= 6; i-- {
		out[i]++
		if out[i] != 0 {
			break
		}
	}
	out[6] = (id[6] & 0xf0) | (out[6] & 0x0f) // keep version nibble
	return out
}
