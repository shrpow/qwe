package llm

import (
	"bufio"
	"bytes"
	"io"
)

// parseSSE consumes a text/event-stream body and calls onEvent with
// each event's data payload. Blank line = event boundary; ":" lines
// are comments; unknown fields ignored; unterminated trailing event
// is dispatched at EOF.
func parseSSE(r io.Reader, onEvent func(data []byte) error) error {
	br := bufio.NewReaderSize(r, 64*1024)
	var data []byte
	flush := func() error {
		if len(data) == 0 {
			return nil
		}
		payload := data
		data = nil
		return onEvent(payload)
	}
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 {
			line = bytes.TrimRight(line, "\r\n")
			switch {
			case len(line) == 0:
				if ferr := flush(); ferr != nil {
					return ferr
				}
			case line[0] == ':':
				// comment
			case bytes.HasPrefix(line, []byte("data:")):
				v := bytes.TrimPrefix(line, []byte("data:"))
				v = bytes.TrimPrefix(v, []byte(" "))
				if len(data) > 0 {
					data = append(data, '\n')
				}
				data = append(data, v...)
			}
		}
		if err != nil {
			if err == io.EOF {
				return flush()
			}
			return err
		}
	}
}

// chunk is one streamed chat-completions chunk (also covers the
// non-stream JSON reply via Message).
type chunk struct {
	Error   *wireError `json:"error"`
	Usage   *wireUsage `json:"usage"`
	Choices []struct {
		Delta        wireDelta  `json:"delta"`
		Message      *wireDelta `json:"message"`
		FinishReason string     `json:"finish_reason"`
	} `json:"choices"`
}

type wireError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"`
}

type wireDelta struct {
	Content    string          `json:"content"`
	Reasoning  string          `json:"reasoning_content"`
	Reasoning2 string          `json:"reasoning"`
	ToolCalls  []wireToolDelta `json:"tool_calls"`
}

type wireToolDelta struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type wireUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	PromptTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	PromptCacheHitTokens    int `json:"prompt_cache_hit_tokens"`
	CompletionTokens        int `json:"completion_tokens"`
	CompletionTokensDetails *struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// normalize converts wire usage to the public Usage.
func normalize(u *wireUsage) Usage {
	if u == nil {
		return Usage{}
	}
	out := Usage{
		Input:     u.PromptTokens,
		Output:    u.CompletionTokens,
		Reasoning: 0,
	}
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 {
		out.Cached = u.PromptTokensDetails.CachedTokens
	} else if u.PromptCacheHitTokens > 0 {
		out.Cached = u.PromptCacheHitTokens
	}
	if u.CompletionTokensDetails != nil {
		out.Reasoning = u.CompletionTokensDetails.ReasoningTokens
	}
	return out
}
