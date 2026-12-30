package agent

import (
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

// PresetConfig configures any built-in coding-agent preset (agy, claude-code,
// codex, opencode). Leaving Binary or Args empty uses the preset defaults.
type PresetConfig struct {
	Name      string
	Binary    string
	Args      []string
	Model     string
	Effort    string
	LocalOnly bool
	Timeout   time.Duration
	Env       map[string]string
	Observer  meter.Observer
}

func presetValue(val, fallback string) string {
	if s := strings.TrimSpace(val); s != "" {
		return s
	}
	return fallback
}

func presetArgs(args, fallback []string) []string {
	if len(args) > 0 {
		return args
	}
	return fallback
}

// NewAgy constructs the built-in Antigravity (`agy`) CLI preset.
func NewAgy(cfg PresetConfig, opts ...Option) (*Runner, error) {
	return NewGeneric(GenericConfig{
		Name: presetValue(cfg.Name, "agy"),
		Kind: "agy",
		Binary: presetValue(cfg.Binary, "agy"),
		ArgsTemplate: presetArgs(cfg.Args, []string{
			"--output-format", "json",
			"--sandbox",
			"--disable-slash-commands",
			"--mode", "{{mode}}",
			"--model", "{{model}}",
			"--effort", "{{effort}}",
			"--print-timeout", "{{timeout}}",
			"--json-schema", "{{schema_path}}",
			// Attach the prompt directly to --print at the end; a bare --print
			// before --output-format causes agy to consume "--output-format" as
			// the prompt value.
			"--print={{prompt}}",
		}),
		PlanModeArg:  "plan",
		EditModeArg:  "accept-edits",
		Model:        cfg.Model,
		Effort:       cfg.Effort,
		OutputParser: "json",
		StdinMode:    false,
		LocalOnly:    cfg.LocalOnly,
		Timeout:      cfg.Timeout,
		Env:          cfg.Env,
		Observer:     cfg.Observer,
	}, opts...)
}

// NewClaudeCode constructs the built-in Claude Code (`claude`) CLI preset.
func NewClaudeCode(cfg PresetConfig, opts ...Option) (*Runner, error) {
	return NewGeneric(GenericConfig{
		Name:   presetValue(cfg.Name, "claude-code"),
		Kind:   "claude-code",
		Binary: presetValue(cfg.Binary, "claude"),
		ArgsTemplate: presetArgs(cfg.Args, []string{
			"-p",
			"--output-format", "json",
			"--permission-mode", "{{mode}}",
			"--model", "{{model}}",
			"--json-schema", "{{schema_path}}",
		}),
		PlanModeArg:  "plan",
		EditModeArg:  "acceptEdits",
		Model:        cfg.Model,
		Effort:       cfg.Effort,
		OutputParser: "json",
		StdinMode:    true,
		LocalOnly:    cfg.LocalOnly,
		Timeout:      cfg.Timeout,
		Env:          cfg.Env,
		Observer:     cfg.Observer,
	}, opts...)
}

// NewCodex constructs the built-in OpenAI Codex (`codex`) CLI preset.
func NewCodex(cfg PresetConfig, opts ...Option) (*Runner, error) {
	return NewGeneric(GenericConfig{
		Name:   presetValue(cfg.Name, "codex"),
		Kind:   "codex",
		Binary: presetValue(cfg.Binary, "codex"),
		ArgsTemplate: presetArgs(cfg.Args, []string{
			"exec",
			"--json",
			"--sandbox", "{{mode}}",
			"--model", "{{model}}",
			"--output-schema", "{{schema_path}}",
			"-",
		}),
		PlanModeArg:  "read-only",
		EditModeArg:  "workspace-write",
		Model:        cfg.Model,
		Effort:       cfg.Effort,
		OutputParser: "ndjson",
		StdinMode:    true,
		LocalOnly:    cfg.LocalOnly,
		Timeout:      cfg.Timeout,
		Env:          cfg.Env,
		Observer:     cfg.Observer,
	}, opts...)
}

// NewOpenCode constructs the built-in OpenCode (`opencode`) CLI preset.
func NewOpenCode(cfg PresetConfig, opts ...Option) (*Runner, error) {
	return NewGeneric(GenericConfig{
		Name:   presetValue(cfg.Name, "opencode"),
		Kind:   "opencode",
		Binary: presetValue(cfg.Binary, "opencode"),
		ArgsTemplate: presetArgs(cfg.Args, []string{
			"run",
			"--format", "json",
			"--model", "{{model}}",
			"{{prompt}}",
		}),
		PlanModeArg:  "plan",
		EditModeArg:  "build",
		Model:        cfg.Model,
		Effort:       cfg.Effort,
		OutputParser: "ndjson",
		StdinMode:    false,
		LocalOnly:    cfg.LocalOnly,
		Timeout:      cfg.Timeout,
		Env:          cfg.Env,
		Observer:     cfg.Observer,
	}, opts...)
}
