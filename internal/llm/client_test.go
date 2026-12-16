package llm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// sseServer serves a canned SSE body.
func sseServer(t *testing.T, status int, body string, header map[string]string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for k, v := range header {
			w.Header().Set(k, v)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newClient(url string, retries int) *Client {
	return New(Config{Endpoint: url, Token: "t", MaxRetries: retries, RetryDelay: time.Millisecond})
}

func collect() (func(Delta) error, *[]Delta) {
	var got []Delta
	return func(d Delta) error { got = append(got, d); return nil }, &got
}

func TestSSETextReasoningDeltas(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":4},\"completion_tokens\":2}}\n\n" +
		"data: [DONE]\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, deltas := collect()
	u, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	if u.Input != 10 || u.Cached != 4 || u.Output != 2 {
		t.Fatalf("usage: %+v", u)
	}
	var text, reasoning string
	for _, d := range *deltas {
		text += d.Text
		reasoning += d.Reasoning
	}
	if text != "hello" || reasoning != "think" {
		t.Fatalf("text=%q reasoning=%q", text, reasoning)
	}
	last := (*deltas)[len(*deltas)-1]
	if last.Finish != "stop" {
		t.Fatalf("finish: %q", last.Finish)
	}
}

func TestSSEToolCallAssemblyByIndex(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"co\"}}]}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"mmand\\\":\\\"ls\\\"}\"}}]}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{}\"}}]}}]}\n\n" +
		"data: [DONE]\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, deltas := collect()
	_, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	// loop assembles: apply ToolArgsDelta by ToolIndex
	args := map[int]string{}
	ids := map[int]string{}
	for _, d := range *deltas {
		if d.ToolArgsDelta != "" || d.ToolID != "" {
			args[d.ToolIndex] += d.ToolArgsDelta
			if d.ToolID != "" {
				ids[d.ToolIndex] = d.ToolID
			}
		}
	}
	if args[0] != `{"command":"ls"}` || args[1] != "{}" {
		t.Fatalf("args: %v", args)
	}
	if ids[0] != "call_1" || ids[1] != "call_2" {
		t.Fatalf("ids: %v", ids)
	}
}

func TestSSECacheHitFallback(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":100,\"prompt_cache_hit_tokens\":60,\"completion_tokens\":5}}\n\n" +
		"data: [DONE]\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, _ := collect()
	u, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	if u.Cached != 60 {
		t.Fatalf("fallback cache: %+v", u)
	}
}

func TestSSECommentsGarbageMultilineData(t *testing.T) {
	body := ": keep-alive comment\n" +
		"garbage not json\n\n" +
		"data: {\"choices\":[\n" +
		"data: {\"delta\":{\"content\":\"a\"}}]}\n\n" + // multi-line data event
		"data: [DONE]\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, deltas := collect()
	if _, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil); err != nil {
		t.Fatal(err)
	}
	var text string
	for _, d := range *deltas {
		text += d.Text
	}
	if text != "a" {
		t.Fatalf("multiline data broken: %q", text)
	}
}

func TestInStreamErrorChunk(t *testing.T) {
	body := "data: {\"error\":{\"message\":\"overloaded\"}}\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, deltas := collect()
	_, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err == nil {
		t.Fatal("want failure")
	}
	if !strings.Contains(err.Error(), "overloaded") {
		t.Fatalf("err: %v", err)
	}
	if len(*deltas) != 0 {
		t.Fatalf("deltas leaked: %+v", *deltas)
	}
}

func TestNonStreamJSONFallback(t *testing.T) {
	reply := map[string]any{
		"choices": []any{map[string]any{
			"message":       map[string]any{"role": "assistant", "content": "final answer"},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{"prompt_tokens": 7, "completion_tokens": 3},
	}
	raw, _ := json.Marshal(reply)
	srv := sseServer(t, 200, string(raw), map[string]string{"Content-Type": "application/json"})
	emit, deltas := collect()
	u, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	if u.Input != 7 || u.Output != 3 {
		t.Fatalf("usage: %+v", u)
	}
	if len(*deltas) == 0 || (*deltas)[0].Text != "final answer" {
		t.Fatalf("fallback deltas: %+v", *deltas)
	}
}

func TestRetryOnAnyErrorFullAttempt(t *testing.T) {
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		if n == 1 {
			w.Header().Set("Content-Type", "text/event-stream")
			// emit a delta, then a mid-stream failure: attempt 2 redoes everything
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n"))
			_, _ = w.Write([]byte("data: {\"error\":{\"message\":\"boom mid-stream\"}}\n\n"))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	emit, deltas := collect()
	var retries []int
	u, err := newClient(srv.URL, 3).Stream(context.Background(), Request{Model: "m"}, emit,
		func(attempt int, _ error) { retries = append(retries, attempt) })
	if err != nil {
		t.Fatal(err)
	}
	if n != 2 {
		t.Fatalf("attempts=%d", n)
	}
	if len(retries) != 1 || retries[0] != 1 {
		t.Fatalf("onRetry: %+v", retries)
	}
	// full-attempt semantics: attempt 2 replays its deltas; discarding the
	// stale "half" is the consumer's onRetry job
	var text string
	for _, d := range *deltas {
		text += d.Text
	}
	if text != "halfok" {
		t.Fatalf("deltas: %q", text)
	}
	_ = u
}

func TestRetryEvenOnAuthError(t *testing.T) {
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		w.WriteHeader(401)
		_, _ = w.Write([]byte(`{"error":{"message":"invalid_api_key"}}`))
	}))
	t.Cleanup(srv.Close)
	_, err := newClient(srv.URL, 3).Stream(context.Background(), Request{Model: "m"}, func(Delta) error { return nil }, nil)
	if err == nil {
		t.Fatal("want failure")
	}
	// any error is retried; attempts = maxRetries + 1
	if n != 4 {
		t.Fatalf("attempts=%d", n)
	}
}

func TestRetryOnConnectionError(t *testing.T) {
	// dead endpoint first attempts, then a live one: emulate by a server
	// that closes the connection before writing anything.
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		if n <= 2 {
			panic(http.ErrAbortHandler) // kill connection
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"up\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	emit, deltas := collect()
	_, err := newClient(srv.URL, 4).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	if n != 3 {
		t.Fatalf("attempts=%d", n)
	}
	if len(*deltas) == 0 {
		t.Fatal("no deltas after reconnect")
	}
}

func TestRequestBodyGolden(t *testing.T) {
	var raw []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	req := Request{
		Model: "m1",
		Messages: []Message{
			{Role: "user", Content: "hi"},
		},
		Tools:     []Tool{{Type: "function", Function: ToolFunc{Name: "bash"}}},
		MaxTokens: 99,
	}
	if _, err := newClient(srv.URL, 0).Stream(context.Background(), req, func(Delta) error { return nil }, nil); err != nil {
		t.Fatal(err)
	}
	got := string(raw)
	want := `{"model":"m1","messages":[{"role":"user","content":"hi"}],` +
		`"tools":[{"type":"function","function":{"name":"bash"}}],` +
		`"stream":true,"stream_options":{"include_usage":true},"max_tokens":99}`
	if got != want {
		t.Fatalf("body:\n got %s\nwant %s", got, want)
	}
}

func TestRetryDelayFixed(t *testing.T) {
	// 503 then OK; measure elapsed >= the configured fixed delay
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		if n == 1 {
			w.WriteHeader(503)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	cl := New(Config{Endpoint: srv.URL, Token: "t", MaxRetries: 2, RetryDelay: 300 * time.Millisecond})
	start := time.Now()
	_, err := cl.Stream(context.Background(), Request{Model: "m"}, func(Delta) error { return nil }, nil)
	if err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el < 250*time.Millisecond || el > 3*time.Second {
		t.Fatalf("retry delay not fixed: %v", el)
	}
}

func TestRetrySleepRespectsContext(t *testing.T) {
	srv := sseServer(t, 500, "boom", nil)
	t.Cleanup(srv.Close)
	cl := New(Config{Endpoint: srv.URL, Token: "t", MaxRetries: 3, RetryDelay: 10 * time.Second})
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	_, err := cl.Stream(ctx, Request{Model: "m"}, func(Delta) error { return nil }, nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("want ctx deadline exceeded, got %v", err)
	}
}

func TestFinishLengthMeansIncomplete(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"cut\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n"
	srv := sseServer(t, 200, body, map[string]string{"Content-Type": "text/event-stream"})
	emit, deltas := collect()
	_, err := newClient(srv.URL, 0).Stream(context.Background(), Request{Model: "m"}, emit, nil)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, d := range *deltas {
		if d.Finish == "length" {
			found = true
		}
	}
	if !found {
		t.Fatal("finish_reason=length not surfaced")
	}
}

func TestExhaustedRetries(t *testing.T) {
	srv := sseServer(t, 500, "boom", nil)
	_, err := newClient(srv.URL, 1).Stream(context.Background(), Request{Model: "m"}, func(Delta) error { return nil }, nil)
	if err == nil || !errors.Is(err, err) {
		t.Fatal("want error")
	}
	if !strings.Contains(err.Error(), "500") {
		t.Fatalf("err: %v", err)
	}
}
