package config_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"softwares.drimotta.dev/llm-connector/config"
)

func TestLoadRecursiveIncludeAndOverride(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "base.yml")
	child := filepath.Join(dir, "child.yml")

	baseYAML := `
default: base-ollama
providers:
  base-ollama:
    kind: ollama
    endpoint: http://127.0.0.1:11434
    model: qwen2.5-coder:7b
  claude:
    kind: anthropic
    model: claude-old
    api_key_env: ANTHROPIC_API_KEY
`
	childYAML := `
include:
  - base.yml
default: claude
providers:
  claude:
    kind: anthropic
    model: claude-sonnet-4-20250514
    api_key_env: ANTHROPIC_API_KEY
`
	if err := os.WriteFile(base, []byte(baseYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(child, []byte(childYAML), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg, err := config.Load(child)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.DefaultName() != "claude" {
		t.Fatalf("DefaultName() = %q, want claude", cfg.DefaultName())
	}
	if got := cfg.Providers["claude"].Model; got != "claude-sonnet-4-20250514" {
		t.Fatalf("child override model = %q", got)
	}
	if got := cfg.Providers["base-ollama"].Model; got != "qwen2.5-coder:7b" {
		t.Fatalf("inherited base model = %q", got)
	}
}

func TestLoadCircularIncludeError(t *testing.T) {
	dir := t.TempDir()
	a := filepath.Join(dir, "a.yml")
	b := filepath.Join(dir, "b.yml")
	if err := os.WriteFile(a, []byte("include:\n  - b.yml\nproviders: {}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(b, []byte("include:\n  - a.yml\nproviders: {}\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	_, err := config.Load(a)
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "circular") {
		t.Fatalf("expected circular include error, got %v", err)
	}
}

func TestLoadMissingIncludeError(t *testing.T) {
	dir := t.TempDir()
	a := filepath.Join(dir, "a.yml")
	if err := os.WriteFile(a, []byte("include:\n  - nope.yml\nproviders: {}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := config.Load(a); err == nil {
		t.Fatal("expected error for missing include")
	}
}

func TestLoadLegacyAliasesAndFallback(t *testing.T) {
	dir := t.TempDir()
	legacy := filepath.Join(dir, "legacy.yml")
	content := `
default_provider: local-embed
providers:
  local-embed:
    type: ollama
    endpoint: http://localhost:11434
    model: nomic-embed-text
    dimensions: 768
  remote-gpt:
    type: openai
    model: gpt-4.1
    api_key_env: OPENAI_API_KEY
    timeout: 90s
`
	if err := os.WriteFile(legacy, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	missing := filepath.Join(dir, "missing.yml")
	cfg, err := config.Load(missing, legacy)
	if err != nil {
		t.Fatalf("Load fallback failed: %v", err)
	}
	if cfg.DefaultName() != "local-embed" {
		t.Fatalf("DefaultName() = %q, want local-embed", cfg.DefaultName())
	}
	embedProf := cfg.Providers["local-embed"]
	if embedProf.CanonicalKind() != "ollama" {
		t.Fatalf("CanonicalKind = %q, want ollama", embedProf.CanonicalKind())
	}
	if !embedProf.IsLocalOnly() {
		t.Fatal("ollama should default IsLocalOnly() to true")
	}
	if embedProf.BatchSize != 0 && embedProf.EffectiveBatchSize() != embedProf.BatchSize {
		t.Fatal("unexpected batch size")
	}
	if embedProf.EffectiveBatchSize() != 32 {
		t.Fatalf("EffectiveBatchSize() = %d, want 32", embedProf.EffectiveBatchSize())
	}

	gptProf := cfg.Providers["remote-gpt"]
	if gptProf.CanonicalKind() != "openai-compat" {
		t.Fatalf("openai alias CanonicalKind = %q, want openai-compat", gptProf.CanonicalKind())
	}
	if gptProf.IsLocalOnly() {
		t.Fatal("openai-compat should default IsLocalOnly() to false")
	}
	if gptProf.ParsedTimeout(3*time.Minute) != 90*time.Second {
		t.Fatalf("ParsedTimeout = %v, want 90s", gptProf.ParsedTimeout(3*time.Minute))
	}
}

func TestIsLocalOnlyDefaultsAndOverride(t *testing.T) {
	falseVal := false
	trueVal := true
	cases := []struct {
		name string
		prof config.ProviderProfile
		want bool
	}{
		{"ollama default", config.ProviderProfile{Kind: "ollama"}, true},
		{"ollama override false", config.ProviderProfile{Kind: "ollama", LocalOnly: &falseVal}, false},
		{"anthropic default", config.ProviderProfile{Kind: "anthropic"}, false},
		{"gemini default", config.ProviderProfile{Kind: "gemini"}, false},
		{"agy default", config.ProviderProfile{Kind: "agy"}, false},
		{"claude-code default", config.ProviderProfile{Kind: "claude-code"}, false},
		{"codex default", config.ProviderProfile{Kind: "codex"}, false},
		{"opencode default", config.ProviderProfile{Kind: "opencode"}, false},
		{"extcli default", config.ProviderProfile{Kind: "extcli"}, false},
		{"extcli override true", config.ProviderProfile{Kind: "extcli", LocalOnly: &trueVal}, true},
	}
	for _, tc := range cases {
		if got := tc.prof.IsLocalOnly(); got != tc.want {
			t.Errorf("%s: IsLocalOnly() = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestValidate(t *testing.T) {
	valid := config.ProvidersFile{
		Default: "local",
		Providers: map[string]config.ProviderProfile{
			"local": {Kind: "ollama", Model: "qwen2.5-coder:14b", Endpoint: "http://127.0.0.1:11434"},
			"agent": {Kind: "claude-code", Model: "sonnet"},
			"cust":  {Kind: "extcli", Command: "my-cli"},
		},
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("expected valid config, got %v", err)
	}

	invalids := []struct {
		name string
		cfg  config.ProvidersFile
	}{
		{"empty providers", config.ProvidersFile{}},
		{"missing default ref", config.ProvidersFile{Default: "nope", Providers: map[string]config.ProviderProfile{"a": {Kind: "ollama", Model: "m"}}}},
		{"unknown kind", config.ProvidersFile{Providers: map[string]config.ProviderProfile{"a": {Kind: "magic", Model: "m"}}}},
		{"api missing model", config.ProvidersFile{Providers: map[string]config.ProviderProfile{"a": {Kind: "anthropic"}}}},
		{"extcli missing command", config.ProvidersFile{Providers: map[string]config.ProviderProfile{"a": {Kind: "extcli"}}}},
		{"negative dimensions", config.ProvidersFile{Providers: map[string]config.ProviderProfile{"a": {Kind: "ollama", Model: "m", Dimensions: -1}}}},
		{"invalid output parser", config.ProvidersFile{Providers: map[string]config.ProviderProfile{"a": {Kind: "extcli", Command: "c", OutputParser: "xml"}}}},
	}
	for _, tc := range invalids {
		if err := tc.cfg.Validate(); err == nil {
			t.Errorf("%s: expected validation error", tc.name)
		}
	}
}

func TestDefaultSearchPaths(t *testing.T) {
	env := func(key string) (string, bool) {
		if key == "XDG_CONFIG_HOME" {
			return "/tmp/xdg", true
		}
		return "", false
	}
	paths := config.DefaultSearchPaths("my-app", env, "/home/user")
	if len(paths) != 1 || paths[0] != filepath.Join("/tmp/xdg", "my-app", "llm-providers.yml") {
		t.Fatalf("unexpected paths: %v", paths)
	}
	fallback := config.DefaultSearchPathsWithFallbacks("my-app", env, "/home/user", "other-app")
	if len(fallback) != 2 || fallback[1] != filepath.Join("/tmp/xdg", "other-app", "llm-providers.yml") {
		t.Fatalf("unexpected fallback paths: %v", fallback)
	}
}
