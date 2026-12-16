package main

import (
	"context"
	"fmt"
	"path/filepath"
	"time"

	"qwe/internal/config"
	"qwe/internal/llm"
	"qwe/internal/sandbox"
)

func testCfg() config.Config {
	effort := "" // omit reasoning_effort in test requests
	return config.Config{
		Model: "m1", Endpoint: "http://x", ContextLimit: 1000, OutputTokenLimit: 100,
		KeepRecentTokens: 16000, KeepRecentTurns: 8, MaskBatchTurns: 5,
		InlineOutputMaxBytes: 2048, FullOutputMaxBytes: 4096, CommandTimeoutSec: 10,
		ReasoningEffort: &effort,
	}
}

func newBashAt(dir string) *sandbox.Bash {
	return sandbox.New(filepath.Join(dir, ".qwe", "traces"), dir, 10)
}

// fakeBash returns scripted results.
type fakeBash struct{ results []sandbox.Result }

func (f *fakeBash) Run(_ context.Context, command string, _ time.Duration) (sandbox.Result, error) {
	if len(f.results) == 0 {
		return sandbox.Result{}, nil
	}
	r := f.results[0]
	f.results = f.results[1:]
	return r, nil
}

// scriptedLLM replays canned replies and records requests.
type scriptedLLM struct {
	replies  [][]llm.Delta
	requests []llm.Request
}

func (f *scriptedLLM) Stream(_ context.Context, req llm.Request, emit func(llm.Delta) error, _ func(int, error)) (llm.Usage, error) {
	f.requests = append(f.requests, req)
	if len(f.replies) == 0 {
		return llm.Usage{}, fmt.Errorf("no scripted reply")
	}
	for _, d := range f.replies[0] {
		if err := emit(d); err != nil {
			return llm.Usage{}, err
		}
	}
	f.replies = f.replies[1:]
	return llm.Usage{Input: 10, Output: 2}, nil
}
