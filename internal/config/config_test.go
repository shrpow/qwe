package config

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func write(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestDefaultsFilled(t *testing.T) {
	cfg, err := Load(write(t, `{"model":"m","endpoint":"https://x","context_limit":100,"output_token_limit":10,"token":"k"}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.KeepRecentTokens != 24000 || cfg.KeepRecentTurns != 12 || cfg.MaskBatchTurns != 10 ||
		cfg.InlineOutputMaxBytes != 2048 || cfg.FullOutputMaxBytes != 16384 || cfg.CommandTimeoutSec != 120 ||
		cfg.MaxRetries != 3 || cfg.RetryTimeoutMS != 2000 {
		t.Fatalf("defaults not applied: %+v", cfg)
	}
	if cfg.Effort() != "medium" {
		t.Fatalf("effort default: %q", cfg.Effort())
	}
}

func TestReasoningEffortExplicit(t *testing.T) {
	// explicit "" must survive: no reasoning_effort in requests
	cfg, err := Load(write(t, `{"model":"m","endpoint":"https://x","context_limit":1,"output_token_limit":1,"reasoning_effort":""}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Effort() != "" {
		t.Fatalf("explicit empty overwritten: %q", cfg.Effort())
	}
	for _, v := range []string{"none", "minimal", "low", "medium", "high"} {
		if _, err := Load(write(t, fmt.Sprintf(`{"model":"m","endpoint":"https://x","context_limit":1,"output_token_limit":1,"reasoning_effort":%q}`, v))); err != nil {
			t.Fatalf("value %q rejected: %v", v, err)
		}
	}
	if _, err := Load(write(t, `{"model":"m","endpoint":"https://x","context_limit":1,"output_token_limit":1,"reasoning_effort":"banana"}`)); err == nil {
		t.Fatal("invalid effort accepted")
	}
}

func TestMissingRequiredRejected(t *testing.T) {
	if _, err := Load(write(t, `{"endpoint":"https://x","context_limit":1,"output_token_limit":1}`)); err == nil {
		t.Fatal("expected error: model missing")
	}
	if _, err := Load(write(t, `{"model":"m","context_limit":1,"output_token_limit":1}`)); err == nil {
		t.Fatal("expected error: endpoint missing")
	}
	if _, err := Load(write(t, `{"model":"m","endpoint":"https://x","output_token_limit":1}`)); err == nil {
		t.Fatal("expected error: context_limit missing")
	}
}

func TestThresholdBounds(t *testing.T) {
	if _, err := Load(write(t, `{"model":"m","endpoint":"e","context_limit":-5,"output_token_limit":1}`)); err == nil {
		t.Fatal("expected error: negative context_limit")
	}
}

func TestTokenEnvResolution(t *testing.T) {
	t.Setenv("QWE_TEST_KEY", "secret-value")
	cfg, err := Load(write(t, `{"model":"m","endpoint":"e","context_limit":1,"output_token_limit":1,"token":"QWE_TEST_KEY"}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Token != "secret-value" {
		t.Fatalf("token = %q, want env value", cfg.Token)
	}
}

func TestTokenLiteralWhenEnvUnset(t *testing.T) {
	os.Unsetenv("QWE_MISSING_KEY")
	cfg, err := Load(write(t, `{"model":"m","endpoint":"e","context_limit":1,"output_token_limit":1,"token":"literal-token"}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Token != "literal-token" {
		t.Fatalf("token = %q, want literal", cfg.Token)
	}
}
