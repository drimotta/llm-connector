// Package agent executes external coding-agent CLIs (such as agy, Claude Code,
// Codex, OpenCode, or custom local wrapper scripts) with placeholder expansion,
// temporary JSON schema lifecycle management, output parsing, and native
// meter.CallEvent auditing.
package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

// Mode selects read-only planning/review versus file-editing execution.
type Mode string

const (
	ModePlan Mode = "plan"
	ModeEdit Mode = "edit"
)

// Request describes a single external CLI invocation.
type Request struct {
	Workdir    string
	Mode       Mode
	Prompt     string
	JSONSchema map[string]any
}

// Response captures parsed output, token usage, timing, and the UUID v7 CallID
// correlating to the emitted meter.CallEvent.
type Response struct {
	CallID   string
	Content  string
	Usage    meter.Usage
	Duration time.Duration
	Raw      string
}

// ExecFunc executes a subprocess in workdir with optional stdin and returns
// combined stdout/stderr output.
type ExecFunc func(ctx context.Context, workdir, stdin, name string, args ...string) ([]byte, error)

// Option customizes a Runner.
type Option func(*Runner)

// WithExec overrides subprocess execution for deterministic unit tests.
func WithExec(fn ExecFunc) Option {
	return func(r *Runner) {
		if fn != nil {
			r.execFn = fn
		}
	}
}

// WithObserver attaches or overrides the meter.Observer on a Runner.
func WithObserver(obs meter.Observer) Option {
	return func(r *Runner) {
		if obs != nil {
			r.observer = obs
		}
	}
}

// GenericConfig declaratively configures any external coding-agent CLI.
type GenericConfig struct {
	Name         string
	Kind         string
	Binary       string
	ArgsTemplate []string
	PlanModeArg  string
	EditModeArg  string
	PlanArgs     []string
	EditArgs     []string
	Model        string
	Effort       string
	OutputParser string // "json" (default), "ndjson", or "text"
	StdinMode    bool   // true writes prompt to stdin; false expands {{prompt}}
	LocalOnly    bool
	Timeout      time.Duration
	Env          map[string]string
	Observer     meter.Observer
}

// Runner invokes a configured external coding-agent CLI and emits audit events.
type Runner struct {
	name       string
	kind       string
	binary     string
	model      string
	localOnly  bool
	timeout    time.Duration
	parser     string
	stdinMode  bool
	usesSchema bool
	observer   meter.Observer
	execFn     ExecFunc
	buildArgs  func(req Request, schemaPath, schemaJSON string) (string, []string)
}

// NewGeneric constructs a config-driven external CLI runner.
func NewGeneric(cfg GenericConfig, opts ...Option) (*Runner, error) {
	bin := strings.TrimSpace(cfg.Binary)
	if bin == "" {
		return nil, fmt.Errorf("agent runner requires a binary name or path")
	}
	name := strings.TrimSpace(cfg.Name)
	if name == "" {
		name = filepath.Base(bin)
	}
	kind := strings.TrimSpace(cfg.Kind)
	if kind == "" {
		kind = "extcli"
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Minute
	}
	parser := strings.ToLower(strings.TrimSpace(cfg.OutputParser))
	if parser == "" {
		parser = "json"
	}
	switch parser {
	case "json", "ndjson", "text":
	default:
		return nil, fmt.Errorf("agent %q unsupported output_parser %q (use json, ndjson, or text)", name, parser)
	}
	planMode := cfg.PlanModeArg
	// Preserve empty PlanModeArg when PlanArgs supplies mode-specific flags (such
	// as agy read-only runs where passing `--mode plan` blocks on interactive approval).
	if planMode == "" && len(cfg.PlanArgs) == 0 {
		planMode = "plan"
	}
	editMode := cfg.EditModeArg
	if editMode == "" && len(cfg.EditArgs) == 0 {
		editMode = "accept-edits"
	}
	usesSchemaPath := false
	for _, tok := range cfg.ArgsTemplate {
		if strings.Contains(tok, "{{schema_path}}") {
			usesSchemaPath = true
			break
		}
	}

	r := &Runner{
		name:       name,
		kind:       kind,
		binary:     bin,
		model:      strings.TrimSpace(cfg.Model),
		localOnly:  cfg.LocalOnly,
		timeout:    timeout,
		parser:     parser,
		stdinMode:  cfg.StdinMode,
		usesSchema: usesSchemaPath,
		observer:   cfg.Observer,
		execFn: func(ctx context.Context, workdir, stdin, name string, args ...string) ([]byte, error) {
			return defaultExec(ctx, workdir, stdin, cfg.Env, name, args...)
		},
		buildArgs: func(req Request, schemaPath, schemaJSON string) (string, []string) {
			modeVal := planMode
			modeExtra := cfg.PlanArgs
			if req.Mode == ModeEdit {
				modeVal = editMode
				modeExtra = cfg.EditArgs
			}
			repl := map[string]string{
				"{{mode}}":        modeVal,
				"{{model}}":       strings.TrimSpace(cfg.Model),
				"{{effort}}":      strings.TrimSpace(cfg.Effort),
				"{{timeout}}":     timeout.String(),
				"{{schema_path}}": schemaPath,
				"{{schema_json}}": schemaJSON,
				"{{prompt}}":      req.Prompt,
			}
			// Use a single-pass replacer so prompt text containing literal
			// placeholder tokens (such as {{model}}) is never double-expanded.
			replacer := strings.NewReplacer(
				"{{mode}}", repl["{{mode}}"],
				"{{model}}", repl["{{model}}"],
				"{{effort}}", repl["{{effort}}"],
				"{{timeout}}", repl["{{timeout}}"],
				"{{schema_path}}", repl["{{schema_path}}"],
				"{{schema_json}}", repl["{{schema_json}}"],
				"{{prompt}}", repl["{{prompt}}"],
			)
			args := make([]string, 0, len(cfg.ArgsTemplate)+len(modeExtra))
			for i := 0; i < len(cfg.ArgsTemplate); i++ {
				tok := cfg.ArgsTemplate[i]
				if tok == "{{mode_args}}" {
					args = append(args, modeExtra...)
					continue
				}
				// Omit optional flag+value pairs when the placeholder expands empty
				// so CLIs do not receive dangling flags like `--model ""`.
				if strings.HasPrefix(tok, "-") && i+1 < len(cfg.ArgsTemplate) {
					next := cfg.ArgsTemplate[i+1]
					if val, isPh := repl[next]; isPh && val == "" {
						i++
						continue
					}
				}
				if val, isPh := repl[tok]; isPh {
					if val == "" {
						continue
					}
					args = append(args, val)
					continue
				}
				args = append(args, replacer.Replace(tok))
			}
			return bin, args
		},
	}
	for _, opt := range opts {
		if opt != nil {
			opt(r)
		}
	}
	return r, nil
}

// Name returns the configured provider profile name for this runner.
func (r *Runner) Name() string { return r.name }

// Model returns the configured model identifier passed to the external CLI.
func (r *Runner) Model() string { return r.model }

// LocalOnly reports whether this runner is restricted to local-only execution.
func (r *Runner) LocalOnly() bool { return r.localOnly }

// HealthCheck verifies the configured CLI binary exists on PATH (or at its
// explicit filesystem path).
func (r *Runner) HealthCheck(_ context.Context) error {
	if _, err := exec.LookPath(r.binary); err != nil {
		return fmt.Errorf("agent %q binary %q not found: %w", r.name, r.binary, err)
	}
	return nil
}

// Run executes the configured external CLI and emits a meter.CallEvent on both
// success and failure.
func (r *Runner) Run(ctx context.Context, req Request) (resp Response, err error) {
	callID := meter.NewCallID()
	started := time.Now().UTC()
	mode := req.Mode
	if mode == "" {
		mode = ModePlan
	}
	defer func() {
		resp.CallID = callID
		resp.Duration = time.Since(started)
		meter.Emit(ctx, r.observer, meter.CallEvent{
			ID:        callID,
			Operation: meter.OpAgent,
			Provider:  r.name,
			Kind:      r.kind,
			Model:     r.model,
			LocalOnly: r.localOnly,
			StartedAt: started,
			Duration:  resp.Duration,
			Usage:     resp.Usage,
			Mode:      string(mode),
			Workdir:   req.Workdir,
			Error:     meter.SanitizeError(err),
		})
	}()

	runCtx := ctx
	if r.timeout > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, r.timeout)
		defer cancel()
	}

	var schemaPath, schemaJSON string
	if len(req.JSONSchema) > 0 {
		rawSchema, marshalErr := json.Marshal(req.JSONSchema)
		if marshalErr != nil {
			return Response{}, fmt.Errorf("marshal json schema: %w", marshalErr)
		}
		schemaJSON = string(rawSchema)
		if r.usesSchema {
			tmpDir, tmpErr := os.MkdirTemp("", "llm-connector-schema-*")
			if tmpErr != nil {
				return Response{}, fmt.Errorf("create schema temp dir: %w", tmpErr)
			}
			defer os.RemoveAll(tmpDir)
			schemaPath = filepath.Join(tmpDir, "schema.json")
			if writeErr := os.WriteFile(schemaPath, rawSchema, 0o600); writeErr != nil {
				return Response{}, fmt.Errorf("write json schema: %w", writeErr)
			}
		}
	}

	bin, args := r.buildArgs(req, schemaPath, schemaJSON)
	stdin := ""
	if r.stdinMode {
		stdin = req.Prompt
	}
	rawOut, execErr := r.execFn(runCtx, req.Workdir, stdin, bin, args...)
	rawStr := string(rawOut)
	if execErr != nil {
		return Response{Raw: rawStr}, fmt.Errorf("agent %s failed: %w: %s", r.name, execErr, strings.TrimSpace(rawStr))
	}

	switch r.parser {
	case "text":
		return Response{Content: strings.TrimSpace(rawStr), Raw: rawStr}, nil
	case "ndjson":
		content, usage, parseErr := parseNDJSON(rawStr)
		if parseErr != nil {
			return Response{Usage: usage.Normalize(), Raw: rawStr}, fmt.Errorf("agent %s failed: %w", r.name, parseErr)
		}
		return Response{Content: content, Usage: usage.Normalize(), Raw: rawStr}, nil
	default:
		content, usage, parseErr := parseJSONEnvelope(rawStr)
		if parseErr != nil {
			return Response{Usage: usage.Normalize(), Raw: rawStr}, fmt.Errorf("agent %s failed: %w", r.name, parseErr)
		}
		return Response{Content: content, Usage: usage.Normalize(), Raw: rawStr}, nil
	}
}

func defaultExec(ctx context.Context, workdir, stdin string, extraEnv map[string]string, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	if workdir != "" {
		cmd.Dir = workdir
	}
	if len(extraEnv) > 0 {
		env := os.Environ()
		for k, v := range extraEnv {
			env = append(env, k+"="+v)
		}
		cmd.Env = env
	}
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if err != nil {
		// Include stderr on non-zero exit so CLI failure diagnostics stay intact,
		// while keeping stdout clean on success so warning logs never corrupt JSON parsing.
		var combined bytes.Buffer
		if stdout.Len() > 0 {
			combined.Write(stdout.Bytes())
			if stderr.Len() > 0 {
				combined.WriteByte('\n')
			}
		}
		combined.Write(stderr.Bytes())
		return combined.Bytes(), err
	}
	return stdout.Bytes(), nil
}

func parseJSONEnvelope(raw string) (string, meter.Usage, error) {
	trimmed := strings.TrimSpace(raw)
	env, ok := decodeJSONObject(trimmed)
	if !ok {
		// Some CLIs emit warning or status lines on stdout before the final JSON
		// envelope; scan backwards for the last valid JSON object line first, then
		// fall back to the outermost brace span for pretty-printed multi-line output.
		lines := strings.Split(trimmed, "\n")
		for i := len(lines) - 1; i >= 0; i-- {
			line := strings.TrimSpace(lines[i])
			if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
				if parsed, valid := decodeJSONObject(line); valid {
					env, ok = parsed, true
					break
				}
			}
		}
	}
	if !ok {
		start := strings.IndexByte(trimmed, '{')
		end := strings.LastIndexByte(trimmed, '}')
		if start >= 0 && end > start {
			if parsed, valid := decodeJSONObject(trimmed[start : end+1]); valid {
				env, ok = parsed, true
			}
		}
	}
	if !ok {
		return trimmed, meter.Usage{}, nil
	}
	usage := extractUsage(env)
	if err := checkEnvelopeError(env); err != nil {
		return "", usage, err
	}
	content := extractContent(env)
	if content == "" {
		content = trimmed
	}
	return content, usage, nil
}

func checkEnvelopeError(env map[string]any) error {
	// CLIs such as claude and agy can exit 0 while reporting provider/quota/auth
	// failures inside the JSON envelope (`is_error: true` or `status: "ERROR"`).
	if isErr, ok := env["is_error"].(bool); ok && isErr {
		detail := extractContent(env)
		if detail == "" {
			if errStr, ok := env["error"].(string); ok {
				detail = errStr
			}
		}
		if detail == "" {
			detail = "unknown CLI error"
		}
		return fmt.Errorf("CLI envelope reported is_error=true: %s", detail)
	}
	if status, ok := env["status"].(string); ok {
		// Match explicit terminal failure statuses rather than rejecting every
		// non-SUCCESS string so NDJSON progress events ("in_progress", "running")
		// and domain JSON payloads ("PASS", "open") are never false positives.
		switch strings.ToUpper(strings.TrimSpace(status)) {
		case "ERROR", "FAILED", "FAILURE", "TIMEOUT", "CANCELLED", "CANCELED", "ABORTED":
			detail := extractContent(env)
			if detail == "" {
				if errStr, ok := env["error"].(string); ok {
					detail = errStr
				}
			}
			return fmt.Errorf("CLI envelope status %q: %s", strings.TrimSpace(status), detail)
		}
	}
	return nil
}

func decodeJSONObject(s string) (map[string]any, bool) {
	var env map[string]any
	if err := json.Unmarshal([]byte(s), &env); err != nil || env == nil {
		return nil, false
	}
	return env, true
}

func parseNDJSON(raw string) (string, meter.Usage, error) {
	var lastText string
	var total meter.Usage
	var envErr error
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || !strings.HasPrefix(line, "{") {
			continue
		}
		var ev map[string]any
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			continue
		}
		if err := checkEnvelopeError(ev); err != nil {
			envErr = err
		}
		if text := extractContent(ev); text != "" {
			lastText = text
		}
		if item, ok := ev["item"].(map[string]any); ok {
			if text, ok := item["text"].(string); ok && text != "" {
				lastText = text
			}
		}
		if part, ok := ev["part"].(map[string]any); ok {
			if text, ok := part["text"].(string); ok && text != "" {
				lastText = text
			}
			total = total.Add(extractUsage(part))
		}
		total = total.Add(extractUsage(ev))
	}
	if envErr != nil {
		return "", total, envErr
	}
	if lastText == "" {
		lastText = strings.TrimSpace(raw)
	}
	return lastText, total, nil
}

func extractContent(m map[string]any) string {
	// Check structured_output first because CLIs invoked with --json-schema
	// (such as agy and claude) place the schema-validated value there while
	// leaving response empty or conversational.
	for _, key := range []string{"structured_output", "result", "response", "content", "output", "text"} {
		val, ok := m[key]
		if !ok || val == nil {
			continue
		}
		switch v := val.(type) {
		case string:
			if v != "" {
				return v
			}
		case map[string]any, []any:
			if encoded, err := json.Marshal(v); err == nil {
				return string(encoded)
			}
		}
	}
	return ""
}

func extractUsage(m map[string]any) meter.Usage {
	var u meter.Usage
	if raw, ok := m["usage"].(map[string]any); ok {
		u.InputTokens = intField(raw, "input_tokens", "prompt_tokens")
		u.OutputTokens = intField(raw, "output_tokens", "completion_tokens")
		u.CachedInputTokens = intField(raw, "cache_read_input_tokens", "cached_input_tokens")
		u.TotalTokens = intField(raw, "total_tokens")
		return u.Normalize()
	}
	if raw, ok := m["tokens"].(map[string]any); ok {
		u.InputTokens = intField(raw, "input", "input_tokens")
		u.OutputTokens = intField(raw, "output", "output_tokens")
		if cache, ok := raw["cache"].(map[string]any); ok {
			u.CachedInputTokens = intField(cache, "read")
		}
		return u.Normalize()
	}
	return u
}

func intField(m map[string]any, keys ...string) int {
	for _, k := range keys {
		if v, ok := m[k].(float64); ok && v > 0 {
			return int(v)
		}
	}
	return 0
}
