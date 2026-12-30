// Package config loads, merges, and validates parametrized YAML provider
// registries for LLM APIs, embedding endpoints, and external coding-agent CLIs.
package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// EnvLookup abstracts os.LookupEnv so config resolution and secret lookup can
// be unit-tested deterministically without mutating process environment state.
type EnvLookup func(key string) (string, bool)

// ProviderProfile declares a single named LLM API, embedding endpoint, or
// external coding-agent CLI backend in YAML.
// Secrets are always referenced indirectly via APIKeyEnv so credentials never
// live in configuration files.
type ProviderProfile struct {
	Kind      string `yaml:"kind,omitempty"`
	Type      string `yaml:"type,omitempty"` // Legacy alias for kind.
	Model     string `yaml:"model,omitempty"`
	Endpoint  string `yaml:"endpoint,omitempty"`
	APIKeyEnv string `yaml:"api_key_env,omitempty"`
	LocalOnly *bool  `yaml:"local_only,omitempty"`
	Timeout   string `yaml:"timeout,omitempty"`

	// Ollama / deterministic generation tuning.
	NumCtx int  `yaml:"num_ctx,omitempty"`
	Seed   *int `yaml:"seed,omitempty"`

	// Embedding options.
	Dimensions int `yaml:"dimensions,omitempty"`
	BatchSize  int `yaml:"batch_size,omitempty"`

	// External CLI / coding-agent options.
	Command      string            `yaml:"command,omitempty"`
	Args         []string          `yaml:"args,omitempty"`
	PlanModeArg  string            `yaml:"plan_mode_arg,omitempty"`
	EditModeArg  string            `yaml:"edit_mode_arg,omitempty"`
	PlanArgs     []string          `yaml:"plan_args,omitempty"`
	EditArgs     []string          `yaml:"edit_args,omitempty"`
	OutputParser string            `yaml:"output_parser,omitempty"`
	StdinMode    *bool             `yaml:"stdin_mode,omitempty"`
	Effort       string            `yaml:"effort,omitempty"`
	Env          map[string]string `yaml:"env,omitempty"`
}

// CanonicalKind normalizes Kind (falling back to legacy Type) and maps common
// aliases (such as "openai" -> "openai-compat") to canonical identifiers.
func (p ProviderProfile) CanonicalKind() string {
	raw := strings.TrimSpace(p.Kind)
	if raw == "" {
		raw = strings.TrimSpace(p.Type)
	}
	kind := strings.ToLower(raw)
	if kind == "openai" {
		return "openai-compat"
	}
	return kind
}

// IsLocalOnly reports whether the profile keeps data strictly on the local host.
// Only ollama defaults to true; all remote APIs and external coding-agent CLIs
// default to false so callers fail closed unless explicitly opted in.
func (p ProviderProfile) IsLocalOnly() bool {
	if p.LocalOnly != nil {
		return *p.LocalOnly
	}
	return p.CanonicalKind() == "ollama"
}

// ParsedTimeout parses Timeout as a Go duration or returns fallback when unset
// or invalid.
func (p ProviderProfile) ParsedTimeout(fallback time.Duration) time.Duration {
	if d, err := time.ParseDuration(strings.TrimSpace(p.Timeout)); err == nil && d > 0 {
		return d
	}
	return fallback
}

// EffectiveBatchSize returns BatchSize when positive, otherwise the default 32.
func (p ProviderProfile) EffectiveBatchSize() int {
	if p.BatchSize > 0 {
		return p.BatchSize
	}
	return 32
}

// ProvidersFile represents a YAML provider registry with optional recursive
// include directives.
type ProvidersFile struct {
	Include         []string                   `yaml:"include,omitempty"`
	Default         string                     `yaml:"default,omitempty"`
	DefaultProvider string                     `yaml:"default_provider,omitempty"` // Legacy alias for default.
	Providers       map[string]ProviderProfile `yaml:"providers"`
}

// DefaultName returns Default (falling back to legacy DefaultProvider).
func (f ProvidersFile) DefaultName() string {
	if name := strings.TrimSpace(f.Default); name != "" {
		return name
	}
	return strings.TrimSpace(f.DefaultProvider)
}

// DefaultSearchPaths returns the primary XDG llm-providers.yml path for appName.
func DefaultSearchPaths(appName string, env EnvLookup, home string) []string {
	return DefaultSearchPathsWithFallbacks(appName, env, home)
}

// DefaultSearchPathsWithFallbacks returns the primary XDG llm-providers.yml
// path for appName followed by any sibling fallback app names.
func DefaultSearchPathsWithFallbacks(appName string, env EnvLookup, home string, fallbacks ...string) []string {
	if env == nil {
		env = os.LookupEnv
	}
	cfgHome, ok := env("XDG_CONFIG_HOME")
	if !ok || strings.TrimSpace(cfgHome) == "" {
		if strings.TrimSpace(home) == "" {
			if h, err := os.UserHomeDir(); err == nil {
				home = h
			}
		}
		if strings.TrimSpace(home) == "" {
			return nil
		}
		cfgHome = filepath.Join(home, ".config")
	}
	paths := []string{filepath.Join(filepath.Clean(cfgHome), appName, "llm-providers.yml")}
	for _, fb := range fallbacks {
		fb = strings.TrimSpace(fb)
		if fb == "" || fb == appName {
			continue
		}
		paths = append(paths, filepath.Join(filepath.Clean(cfgHome), fb, "llm-providers.yml"))
	}
	return paths
}

// Load reads primaryPath if present, otherwise tries fallbackPaths in order.
// Included YAML files are merged recursively (earlier includes provide base
// entries overridden by the importing file).
func Load(primaryPath string, fallbackPaths ...string) (ProvidersFile, error) {
	candidates := append([]string{primaryPath}, fallbackPaths...)
	var chosen string
	for _, candidate := range candidates {
		if strings.TrimSpace(candidate) == "" {
			continue
		}
		if _, err := os.Stat(candidate); err == nil {
			chosen = candidate
			break
		}
	}
	if chosen == "" {
		return ProvidersFile{}, fmt.Errorf("no provider config found (checked %v)", candidates)
	}
	return loadRecursive(chosen, make(map[string]bool))
}

func loadRecursive(path string, visited map[string]bool) (ProvidersFile, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return ProvidersFile{}, err
	}
	if visited[abs] {
		return ProvidersFile{}, fmt.Errorf("circular provider config include detected: %s", abs)
	}
	visited[abs] = true
	defer delete(visited, abs)

	raw, err := os.ReadFile(abs)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return ProvidersFile{}, fmt.Errorf("included provider config not found: %s", abs)
		}
		return ProvidersFile{}, fmt.Errorf("read %s: %w", abs, err)
	}

	var current ProvidersFile
	if err := yaml.Unmarshal(raw, &current); err != nil {
		return ProvidersFile{}, fmt.Errorf("parse %s: %w", abs, err)
	}

	merged := ProvidersFile{Providers: make(map[string]ProviderProfile)}
	baseDir := filepath.Dir(abs)
	for _, inc := range current.Include {
		incPath := inc
		if !filepath.IsAbs(incPath) {
			incPath = filepath.Join(baseDir, incPath)
		}
		sub, err := loadRecursive(incPath, visited)
		if err != nil {
			return ProvidersFile{}, err
		}
		if merged.DefaultName() == "" && sub.DefaultName() != "" {
			merged.Default = sub.DefaultName()
		}
		for k, v := range sub.Providers {
			merged.Providers[k] = v
		}
	}
	if def := current.DefaultName(); def != "" {
		merged.Default = def
	}
	for k, v := range current.Providers {
		merged.Providers[k] = v
	}
	return merged, nil
}

// Validate checks that ProvidersFile defines at least one valid provider, that
// any configured default references an existing entry, and that each profile
// satisfies required fields for its kind.
func (f ProvidersFile) Validate() error {
	if len(f.Providers) == 0 {
		return fmt.Errorf("provider config must define at least one provider")
	}
	if def := f.DefaultName(); def != "" {
		if _, ok := f.Providers[def]; !ok {
			return fmt.Errorf("default provider %q is not defined in providers", def)
		}
	}
	for name, prof := range f.Providers {
		kind := prof.CanonicalKind()
		switch kind {
		case "ollama", "anthropic", "gemini", "openai-compat":
			if strings.TrimSpace(prof.Model) == "" {
				return fmt.Errorf("provider %q (%s): model must not be empty", name, kind)
			}
			if prof.Dimensions < 0 {
				return fmt.Errorf("provider %q (%s): dimensions must not be negative, got %d", name, kind, prof.Dimensions)
			}
		case "agy", "claude-code", "codex", "opencode":
			if err := validateOutputParser(name, prof.OutputParser); err != nil {
				return err
			}
		case "extcli":
			if strings.TrimSpace(prof.Command) == "" {
				return fmt.Errorf("provider %q (extcli): command must not be empty", name)
			}
			if err := validateOutputParser(name, prof.OutputParser); err != nil {
				return err
			}
		default:
			return fmt.Errorf("provider %q: unsupported kind %q", name, kind)
		}
	}
	return nil
}

func validateOutputParser(name, raw string) error {
	p := strings.ToLower(strings.TrimSpace(raw))
	if p == "" || p == "json" || p == "ndjson" || p == "text" {
		return nil
	}
	return fmt.Errorf("provider %q: unsupported output_parser %q (want json, ndjson, or text)", name, raw)
}
