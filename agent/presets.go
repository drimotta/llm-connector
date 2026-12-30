package agent

import (
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

// PresetConfig configures any built-in coding-agent preset (agy, claude-code,
// codex, opencode). Leaving Binary or Args empty uses the preset defaults.
type PresetConfig struct {
	Name        string
	Binary      string
	Args        []string
	PlanModeArg string
	EditModeArg string
	PlanArgs    []string
	EditArgs    []string
	Model       string
	Effort      string
	LocalOnly   bool
	Timeout     time.Duration
	Env         map[string]string
	Observer    meter.Observer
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
		Name:   presetValue(cfg.Name, "agy"),
		Kind:   "agy",
		Binary: presetValue(cfg.Binary, "agy"),
		ArgsTemplate: presetArgs(cfg.Args, []string{
			"--output-format", "json",
			"--disable-slash-commands",
			"--mode", "{{mode}}",
			"{{mode_args}}",
			"--model", "{{model}}",
			"--effort", "{{effort}}",
			"--print-timeout", "{{timeout}}",
			"--json-schema", "{{schema_path}}",
			// Attach the prompt directly to --print at the end; a bare --print
			// before --output-format causes agy to consume "--output-format" as
			// the prompt value.
			"--print={{prompt}}",
		}),
		// Omit --mode in ModePlan (passing --mode plan pauses waiting for human
		// approval) while sandboxing read-only inspection; use --mode auto +
		// --dangerously-skip-permissions in ModeEdit for unattended worktree edits.
		PlanModeArg:  strings.TrimSpace(cfg.PlanModeArg),
		EditModeArg:  presetValue(cfg.EditModeArg, "auto"),
		PlanArgs:     presetArgs(cfg.PlanArgs, []string{"--sandbox"}),
		EditArgs:     presetArgs(cfg.EditArgs, []string{"--dangerously-skip-permissions"}),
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
			"--disable-slash-commands",
			"--permission-mode", "{{mode}}",
			"{{mode_args}}",
			"--model", "{{model}}",
			"--effort", "{{effort}}",
			// Claude Code expects an inline JSON Schema string rather than a file path.
			"--json-schema", "{{schema_json}}",
		}),
		PlanModeArg:  presetValue(cfg.PlanModeArg, "plan"),
		EditModeArg:  presetValue(cfg.EditModeArg, "acceptEdits"),
		PlanArgs:     cfg.PlanArgs,
		EditArgs:     cfg.EditArgs,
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
			"{{mode_args}}",
			"--model", "{{model}}",
			"--output-schema", "{{schema_path}}",
			"-",
		}),
		PlanModeArg:  presetValue(cfg.PlanModeArg, "read-only"),
		EditModeArg:  presetValue(cfg.EditModeArg, "workspace-write"),
		PlanArgs:     cfg.PlanArgs,
		EditArgs:     cfg.EditArgs,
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
			"--agent", "{{mode}}",
			"{{mode_args}}",
			"--model", "{{model}}",
			"{{prompt}}",
		}),
		PlanModeArg:  presetValue(cfg.PlanModeArg, "plan"),
		EditModeArg:  presetValue(cfg.EditModeArg, "build"),
		PlanArgs:     cfg.PlanArgs,
		EditArgs:     cfg.EditArgs,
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
