// Package sandbox executes bash commands in an isolated process group
// and persists full raw outputs under the trace directory.
package sandbox

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"

	"uuid"
)

// Result is the outcome of one command execution. A command failure
// (nonzero exit, timeout kill) is data, never a Go error.
type Result struct {
	ExitCode  int  // -1 when killed by timeout or cancel
	Killed    bool // true when the whole process group was killed
	Duration  time.Duration
	Output    []byte // full raw stdout+stderr (merged)
	TracePath string // full path of the persisted trace file
}

// Bash runs commands via `bash -lc` with the process group isolation.
type Bash struct {
	traceDir   string
	workDir    string
	defTimeout time.Duration
}

// New creates a sandbox writing traces to traceDir, running in workDir.
func New(traceDir, workDir string, timeoutSec int) *Bash {
	return &Bash{
		traceDir:   traceDir,
		workDir:    workDir,
		defTimeout: time.Duration(timeoutSec) * time.Second,
	}
}

// Run executes command; timeout <= 0 uses the configured default.
func (b *Bash) Run(ctx context.Context, command string, timeout time.Duration) (Result, error) {
	if timeout <= 0 {
		timeout = b.defTimeout
	}
	if err := os.MkdirAll(b.traceDir, 0o755); err != nil {
		return Result{}, fmt.Errorf("sandbox: %w", err)
	}
	name := uuid.NewV7().String() + ".out"
	tracePath := filepath.Join(b.traceDir, name)
	traceFile, err := os.Create(tracePath)
	if err != nil {
		return Result{}, fmt.Errorf("sandbox: trace: %w", err)
	}
	defer traceFile.Close()

	var buf bytes.Buffer
	cmd := exec.Command("bash", "-lc", command)
	cmd.Dir = b.workDir
	cmd.Stdin = nil // reads from the null device: stdin is closed
	cmd.Stdout = io.MultiWriter(traceFile, &buf)
	cmd.Stderr = io.MultiWriter(traceFile, &buf) // merged into one stream
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	start := time.Now()
	if err := cmd.Start(); err != nil {
		return Result{}, fmt.Errorf("sandbox: start: %w", err)
	}

	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()

	// All kill+flag mutations happen in this goroutine, so reading the flag
	// after the select is race-free (an AfterFunc callback could lag behind
	// the reaped process and lose the flag).
	killed := false
	var waitErr error
	timer := time.NewTimer(timeout)
	select {
	case waitErr = <-done:
		timer.Stop()
	case <-timer.C:
		killGroup(cmd.Process.Pid)
		killed = true
		waitErr = <-done
	case <-ctx.Done():
		timer.Stop()
		killGroup(cmd.Process.Pid)
		killed = true
		waitErr = <-done
	}

	res := Result{
		Duration:  time.Since(start),
		Output:    buf.Bytes(),
		TracePath: tracePath,
	}
	if killed {
		res.Killed = true
		res.ExitCode = -1
	} else if waitErr != nil {
		if ee, ok := waitErr.(*exec.ExitError); ok {
			res.ExitCode = ee.ExitCode()
		} else {
			res.ExitCode = -1
		}
	}
	return res, nil
}

// killGroup kills the whole process group: the sandbox isolation
// boundary for timeouts and cancels.
func killGroup(pid int) {
	_ = syscall.Kill(-pid, syscall.SIGKILL)
}
