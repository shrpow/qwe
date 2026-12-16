// Package config loads and validates the JSON configuration file.
package config

import (
	"encoding/json"
	"fmt"
	"os"
)

// Config is the plain-data configuration for one agent session.
type Config struct {
	Model                string `json:"model"`
	Endpoint             string `json:"endpoint"`
	Token                string `json:"token"`
	ContextLimit         int    `json:"context_limit"`
	OutputTokenLimit     int    `json:"output_token_limit"`
	KeepRecentTokens     int    `json:"keep_recent_tokens"`
	KeepRecentTurns      int    `json:"keep_recent_turns"`
	MaskBatchTurns       int    `json:"mask_batch_turns"`
	InlineOutputMaxBytes int    `json:"inline_output_max_bytes"`
	FullOutputMaxBytes   int    `json:"full_output_max_bytes"`
	CommandTimeoutSec    int    `json:"command_timeout_sec"`
	MaxRetries           int    `json:"max_retries"`
	RetryTimeoutMS       int    `json:"retry_timeout_ms"`
	// ReasoningEffort: nil -> default "medium"; "" -> omit from requests;
	// otherwise one of none|minimal|low|medium|high.
	ReasoningEffort *string `json:"reasoning_effort"`
}

// Defaults are applied for missing threshold fields.
const (
	DefaultKeepRecentTokens     = 24000
	DefaultKeepRecentTurns      = 12
	DefaultMaskBatchTurns       = 10
	DefaultInlineOutputMaxBytes = 2048
	DefaultFullOutputMaxBytes   = 16384
	DefaultCommandTimeoutSec    = 120
	DefaultMaxRetries           = 3
	DefaultRetryTimeoutMS       = 2000
	DefaultReasoningEffort      = "medium"
)

// ReasoningEfforts are the accepted values of reasoning_effort.
var ReasoningEfforts = map[string]bool{
	"": true, "none": true, "minimal": true, "low": true, "medium": true, "high": true,
}

// Load reads path, applies defaults, validates, resolves the token.
func Load(path string) (Config, error) {
	var cfg Config
	raw, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("config: %w", err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, fmt.Errorf("config: %s: %w", path, err)
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return cfg, err
	}
	cfg.Token = resolveToken(cfg.Token)
	return cfg, nil
}

func (c *Config) applyDefaults() {
	if c.KeepRecentTokens <= 0 {
		c.KeepRecentTokens = DefaultKeepRecentTokens
	}
	if c.KeepRecentTurns <= 0 {
		c.KeepRecentTurns = DefaultKeepRecentTurns
	}
	if c.MaskBatchTurns <= 0 {
		c.MaskBatchTurns = DefaultMaskBatchTurns
	}
	if c.InlineOutputMaxBytes <= 0 {
		c.InlineOutputMaxBytes = DefaultInlineOutputMaxBytes
	}
	if c.FullOutputMaxBytes <= 0 {
		c.FullOutputMaxBytes = DefaultFullOutputMaxBytes
	}
	if c.ReasoningEffort == nil {
		e := DefaultReasoningEffort
		c.ReasoningEffort = &e
	}
	if c.CommandTimeoutSec <= 0 {
		c.CommandTimeoutSec = DefaultCommandTimeoutSec
	}
	if c.MaxRetries <= 0 {
		c.MaxRetries = DefaultMaxRetries
	}
	if c.RetryTimeoutMS <= 0 {
		c.RetryTimeoutMS = DefaultRetryTimeoutMS
	}
}

func (c *Config) validate() error {
	if c.Model == "" {
		return fmt.Errorf("config: model is required")
	}
	if c.Endpoint == "" {
		return fmt.Errorf("config: endpoint is required")
	}
	if c.ContextLimit <= 0 {
		return fmt.Errorf("config: context_limit must be positive")
	}
	if c.OutputTokenLimit <= 0 {
		return fmt.Errorf("config: output_token_limit must be positive")
	}
	if !ReasoningEfforts[*c.ReasoningEffort] {
		return fmt.Errorf("config: reasoning_effort must be one of none|minimal|low|medium|high, got %q", *c.ReasoningEffort)
	}
	return nil
}

// Effort returns the reasoning_effort to put on the wire: the configured
// value (possibly "" = omit) or the default when unset.
func (c *Config) Effort() string {
	if c.ReasoningEffort == nil {
		return DefaultReasoningEffort
	}
	return *c.ReasoningEffort
}

// resolveToken: if value names an existing non-empty env variable,
// the env value is used; otherwise it is a literal bearer token.
func resolveToken(value string) string {
	if value == "" {
		return ""
	}
	if v, ok := os.LookupEnv(value); ok && v != "" {
		return v
	}
	return value
}
