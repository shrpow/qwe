package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"
)

// Config is the client construction data.
type Config struct {
	Endpoint   string // base URL, joined with /chat/completions
	Token      string
	MaxRetries int           // full-attempt retries on any error; default 3
	RetryDelay time.Duration // fixed sleep between attempts; default 2s
}

// Client streams chat completions from an OpenAI-compatible endpoint.
type Client struct {
	url        string
	token      string
	maxRetries int
	retryDelay time.Duration
	hc         *http.Client
}

// New builds a client.
func New(cfg Config) *Client {
	if cfg.MaxRetries <= 0 {
		cfg.MaxRetries = 3
	}
	if cfg.RetryDelay <= 0 {
		cfg.RetryDelay = 2 * time.Second
	}
	return &Client{
		url:        strings.TrimRight(cfg.Endpoint, "/") + "/chat/completions",
		token:      cfg.Token,
		maxRetries: cfg.MaxRetries,
		retryDelay: cfg.RetryDelay,
		hc:         &http.Client{Timeout: 10 * time.Minute},
	}
}

// Stream sends one request; emits deltas as they arrive; returns the
// final usage. Any failure — connection error, non-200 status, or
// mid-stream SSE error — retries the whole attempt up to MaxRetries
// times. The consumer must discard previously emitted deltas in
// onRetry before the next attempt starts. Sleeping respects ctx.
func (c *Client) Stream(ctx context.Context, req Request, emit func(Delta) error, onRetry func(attempt int, err error)) (Usage, error) {
	req.Stream = true
	req.StreamOptions = &StreamOptions{IncludeUsage: true}
	body, err := json.Marshal(req)
	if err != nil {
		return Usage{}, &Failure{Msg: "marshal request: " + err.Error()}
	}
	var usage Usage
	var lastErr error
	for attempt := 0; attempt <= c.maxRetries; attempt++ {
		if attempt > 0 {
			if onRetry != nil {
				onRetry(attempt, lastErr)
			}
			if err := c.sleep(ctx); err != nil {
				return usage, err
			}
		}
		resp, err := c.post(ctx, body)
		if err != nil {
			lastErr = err
		} else {
			u, ferr := c.consume(ctx, resp, emit)
			usage = u
			if ferr == nil {
				return usage, nil
			}
			lastErr = ferr
		}
		if ctx.Err() != nil {
			return usage, ctx.Err()
		}
	}
	return usage, lastErr
}

// sleep waits the fixed retry delay, aborting on ctx cancellation.
func (c *Client) sleep(ctx context.Context) error {
	t := time.NewTimer(c.retryDelay)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *Client) post(ctx context.Context, body []byte) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", c.url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Accept", "text/event-stream")
	resp, err := c.hc.Do(req)
	if err != nil {
		return nil, err
	}
	return resp, nil
}

// consume reads the response: SSE stream or plain JSON fallback.
// Returns accumulated usage and a typed failure (nil on success).
func (c *Client) consume(ctx context.Context, resp *http.Response, emit func(Delta) error) (Usage, *Failure) {
	defer resp.Body.Close()
	usage := Usage{}
	if resp.StatusCode != http.StatusOK {
		snip, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return usage, &Failure{Status: resp.StatusCode, Msg: strings.TrimSpace(string(snip))}
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		return c.consumeJSON(resp.Body, emit)
	}

	as := newAssembler()
	streamErr := parseSSE(resp.Body, func(data []byte) error {
		if string(data) == "[DONE]" {
			return nil
		}
		var ch chunk
		if err := json.Unmarshal(data, &ch); err != nil {
			return nil // tolerate non-JSON keep-alive lines
		}
		if ch.Error != nil {
			return &Failure{Msg: ch.Error.Message}
		}
		if ch.Usage != nil {
			usage = normalize(ch.Usage)
		}
		for _, choice := range ch.Choices {
			d := choice.Delta
			if choice.Message != nil {
				d = *choice.Message
			}
			if d.Reasoning == "" && d.Reasoning2 != "" {
				d.Reasoning = d.Reasoning2
			}
			if err := as.step(d, emit); err != nil {
				return err
			}
			if choice.FinishReason != "" {
				if err := emit(Delta{Finish: choice.FinishReason}); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if streamErr != nil {
		if f, ok := streamErr.(*Failure); ok {
			return usage, f
		}
		return usage, &Failure{Msg: streamErr.Error()}
	}
	return usage, nil
}

// consumeJSON handles endpoints that ignore stream:true.
func (c *Client) consumeJSON(r io.Reader, emit func(Delta) error) (Usage, *Failure) {
	raw, err := io.ReadAll(r)
	if err != nil {
		return Usage{}, &Failure{Msg: err.Error()}
	}
	var ch chunk
	if err := json.Unmarshal(raw, &ch); err != nil {
		return Usage{}, &Failure{Msg: "bad JSON reply: " + err.Error()}
	}
	if ch.Error != nil {
		return Usage{}, &Failure{Msg: ch.Error.Message}
	}
	usage := normalize(ch.Usage)
	as := newAssembler()
	for _, choice := range ch.Choices {
		if choice.Message == nil {
			continue
		}
		d := *choice.Message
		if d.Reasoning == "" && d.Reasoning2 != "" {
			d.Reasoning = d.Reasoning2
		}
		if err := as.step(d, emit); err != nil {
			return usage, &Failure{Msg: err.Error()}
		}
		if choice.FinishReason != "" {
			_ = emit(Delta{Finish: choice.FinishReason})
		}
	}
	return usage, nil
}

// assembler assembles streamed deltas into consumer events,
// concatenating tool-call arguments by index.
type assembler struct {
	tools []ToolCall
}

func newAssembler() *assembler { return &assembler{} }

func (a *assembler) step(d wireDelta, emit func(Delta) error) error {
	if d.Reasoning != "" {
		if err := emit(Delta{Reasoning: d.Reasoning}); err != nil {
			return err
		}
	}
	if d.Content != "" {
		if err := emit(Delta{Text: d.Content}); err != nil {
			return err
		}
	}
	for _, tc := range d.ToolCalls {
		for len(a.tools) <= tc.Index {
			a.tools = append(a.tools, ToolCall{Type: "function"})
		}
		t := &a.tools[tc.Index]
		fresh := t.ID == ""
		if tc.ID != "" && t.ID == "" {
			t.ID = tc.ID
		}
		if tc.Function.Name != "" && t.Function.Name == "" {
			t.Function.Name = tc.Function.Name
		}
		t.Function.Arguments += tc.Function.Arguments
		if err := emit(Delta{
			ToolIndex:     tc.Index,
			ToolID:        boolStr(fresh, t.ID),
			ToolName:      boolStr(fresh, t.Function.Name),
			ToolArgsDelta: tc.Function.Arguments,
		}); err != nil {
			return err
		}
	}
	return nil
}

func boolStr(cond bool, s string) string {
	if cond {
		return s
	}
	return ""
}
