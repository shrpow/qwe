// Command qwe is a minimalist Go coding agent harness.
// Entry point only; all wiring happens here.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"qwe/internal/config"
	"qwe/internal/llm"
	"qwe/internal/loop"
	"qwe/internal/sandbox"
	"qwe/internal/session"
)

func main() {
	cfgPath := flag.String("config", "config.json", "path to config file")
	resume := flag.String("resume", "", "resume session: last, a UUID or its prefix (empty = fresh)")
	flag.Parse()
	cfg, err := config.Load(*cfgPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	task := strings.Join(flag.Args(), " ")
	if task == "" {
		raw, _ := io.ReadAll(os.Stdin)
		task = strings.TrimSpace(string(raw))
	}
	if task == "" {
		fmt.Fprintln(os.Stderr, "usage: qwe [--config path] \"task\" (or pipe task on stdin)")
		os.Exit(2)
	}

	if err := bootstrap("."); err != nil {
		fmt.Fprintln(os.Stderr, "bootstrap:", err)
		os.Exit(1)
	}

	sessionPath, sessionID, err := session.StartOrResume(".qwe", *resume)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	loop.Line(os.Stdout, "session", sessionID)
	store, err := session.Open(sessionPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer store.Close()

	bash := sandbox.New(filepath.Join(".qwe", "traces"), ".", cfg.CommandTimeoutSec)
	client := llm.New(llm.Config{
		Endpoint:   cfg.Endpoint,
		Token:      cfg.Token,
		MaxRetries: cfg.MaxRetries,
		RetryDelay: time.Duration(cfg.RetryTimeoutMS) * time.Millisecond,
	})

	l := loop.New(loop.Deps{
		Cfg:   cfg,
		Store: store,
		Bash:  bash,
		LLM:   client,
		Tools: []llm.Tool{bashToolSpec()},
		Paths: loop.Paths{
			PromptMD: filepath.Join(".qwe", "prompt.md"),
			AgentsMD: "AGENTS.md",
		},
		Stdout: os.Stdout,
	})
	os.Exit(l.Run(context.Background(), task))
}

// bashToolSpec is the one static tool schema: identical every request.
func bashToolSpec() llm.Tool {
	return llm.Tool{
		Type: "function",
		Function: llm.ToolFunc{
			Name: "bash",
			Description: "Run one shell command via bash -lc in the working directory. " +
				"stdout and stderr are merged.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "the shell command to execute",
					},
				},
				"required": []string{"command"},
			},
		},
	}
}

// bootstrap creates the .qwe/ layout idempotently.
func bootstrap(root string) error {
	for _, d := range []string{
		filepath.Join(root, ".qwe"),
		filepath.Join(root, ".qwe", "sessions"),
		filepath.Join(root, ".qwe", "traces"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return err
		}
	}
	writeIfAbsent := func(path, content string) error {
		if _, err := os.Stat(path); err == nil {
			return nil
		}
		return os.WriteFile(path, []byte(content), 0o644)
	}
	return writeIfAbsent(filepath.Join(root, ".qwe", "prompt.md"), defaultPromptMD)
}

const defaultPromptMD = `# Contract
You are a coding agent driven by one tool: bash. A reply without a tool call
ends the task; state what was produced and where.

# Environment
- .qwe/sessions/, .qwe/traces/, .qwe/prompt.md and config.json are
  harness-owned: never edit them.
- Large command outputs are offloaded to .qwe/traces/<id>.out; the transcript
  keeps a short view. Read more with: sed -n 'A,Bp' .qwe/traces/<id>.

# Notes
- Write durable findings down as plain text on disk (e.g. a scratchpad or
  todo file in /tmp — not inside the repo). Anything not written down is
  forgotten across turns.
- For needed context, first check the working directory (ls, rg) for local
  notes, docs and skills.
`
