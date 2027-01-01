package agent_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"softwares.drimotta.dev/llm-connector/agent"
	"softwares.drimotta.dev/llm-connector/meter"
)

func TestGenericPlaceholderElisionSchemaLifecycleAndMeter(t *testing.T) {
	var seenBin, seenStdin, seenSchemaPath string
	var seenArgs []string
	var schemaPerm os.FileMode

	mm := meter.NewMemoryMeter()
	r, err := agent.NewGeneric(agent.GenericConfig{
		Name:         "custom-cli",
		Kind:         "extcli",
		Binary:       "my-agent",
		ArgsTemplate: []string{"--mode", "{{mode}}", "--model", "{{model}}", "--effort", "{{effort}}", "--schema", "{{schema_path}}"},
		PlanModeArg:  "read-only",
		EditModeArg:  "write",
		OutputParser: "json",
		StdinMode:    true,
		Timeout:      2 * time.Minute,
		Observer:     mm,
	}, agent.WithExec(func(_ context.Context, _ string, stdin, name string, args ...string) ([]byte, error) {
		seenBin = name
		seenStdin = stdin
		seenArgs = args
		for i := 0; i+1 < len(args); i++ {
			if args[i] == "--schema" {
				seenSchemaPath = args[i+1]
				info, statErr := os.Stat(seenSchemaPath)
				if statErr != nil {
					t.Errorf("expected temp schema file to exist: %v", statErr)
				} else {
					schemaPerm = info.Mode().Perm()
				}
			}
		}
		return []byte(`{"result":"done","usage":{"input_tokens":120,"output_tokens":30,"cache_read_input_tokens":15}}`), nil
	}))
	if err != nil {
		t.Fatalf("NewGeneric failed: %v", err)
	}

	resp, err := r.Run(context.Background(), agent.Request{
		Workdir:    "/tmp/repo",
		Mode:       agent.ModePlan,
		Prompt:     "summarize",
		JSONSchema: map[string]any{"type": "object"},
	})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if seenBin != "my-agent" || seenStdin != "summarize" {
		t.Fatalf("unexpected bin=%q stdin=%q", seenBin, seenStdin)
	}
	if slices.Contains(seenArgs, "--model") || slices.Contains(seenArgs, "--effort") {
		t.Fatalf("expected empty flag pairs to be elided, got %v", seenArgs)
	}
	if !slices.Contains(seenArgs, "read-only") {
		t.Fatalf("expected plan mode arg, got %v", seenArgs)
	}
	if schemaPerm != 0o600 {
		t.Fatalf("schema file perm = %o, want 0600", schemaPerm)
	}
	if _, err := os.Stat(seenSchemaPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected temp schema file %q cleaned up", seenSchemaPath)
	}
	if resp.CallID == "" || resp.Content != "done" || resp.Usage.InputTokens != 120 || resp.Usage.CachedInputTokens != 15 {
		t.Fatalf("unexpected resp: %+v", resp)
	}
	snap := mm.Snapshot()
	if snap.Total.Calls != 1 || snap.Total.Usage.TotalTokens != 150 {
		t.Fatalf("unexpected meter snapshot: %+v", snap)
	}
}

func TestGenericFailureStillAudits(t *testing.T) {
	var events []meter.CallEvent
	r, err := agent.NewGeneric(agent.GenericConfig{
		Name:         "fail-cli",
		Binary:       "fail-bin",
		ArgsTemplate: []string{"{{prompt}}"},
		OutputParser: "text",
		StdinMode:    false,
		Observer: meter.ObserverFunc(func(_ context.Context, ev meter.CallEvent) {
			events = append(events, ev)
		}),
	}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
		return []byte("boom"), errors.New("exit status 2")
	}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(context.Background(), agent.Request{Workdir: "/tmp/x", Mode: agent.ModeEdit, Prompt: "hi"}); err == nil {
		t.Fatal("expected error")
	}
	if len(events) != 1 || events[0].Error == "" || events[0].Mode != "edit" || events[0].Workdir != "/tmp/x" {
		t.Fatalf("unexpected audit events: %+v", events)
	}
}

func TestNDJSONParserExtractsCodexAndOpenCodeEvents(t *testing.T) {
	ndjson := strings.Join([]string{
		`{"type":"thread.started","thread_id":"t1"}`,
		`{"type":"item.completed","item":{"type":"agent_message","text":"final answer"}}`,
		`{"type":"turn.completed","usage":{"input_tokens":80,"output_tokens":20,"cached_input_tokens":5}}`,
	}, "\n")

	r, err := agent.NewCodex(agent.PresetConfig{Model: "o4-mini"}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, args ...string) ([]byte, error) {
		if !slices.Contains(args, "read-only") || !slices.Contains(args, "o4-mini") {
			t.Errorf("unexpected codex args: %v", args)
		}
		return []byte(ndjson), nil
	}))
	if err != nil {
		t.Fatalf("NewCodex failed: %v", err)
	}
	resp, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "review"})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if resp.Content != "final answer" || resp.Usage.InputTokens != 80 || resp.Usage.OutputTokens != 20 || resp.Usage.CachedInputTokens != 5 {
		t.Fatalf("unexpected codex resp: %+v", resp)
	}
}

func TestPresetsBuildExpectedFlags(t *testing.T) {
	cases := []struct {
		name      string
		build     func(opt agent.Option) (*agent.Runner, error)
		mode      agent.Mode
		wantBin   string
		wantFlags []string
	}{
		{
			name: "agy plan",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewAgy(agent.PresetConfig{Model: "gemini-2.5-pro", Effort: "high"}, opt)
			},
			mode:      agent.ModePlan,
			wantBin:   "agy",
			wantFlags: []string{"--output-format", "json", "--sandbox", "--disable-slash-commands", "--model", "gemini-2.5-pro", "--effort", "high", "--print=go!"},
		},
		{
			name: "agy edit",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewAgy(agent.PresetConfig{Model: "gemini-2.5-pro"}, opt)
			},
			mode:      agent.ModeEdit,
			wantBin:   "agy",
			wantFlags: []string{"--output-format", "json", "--disable-slash-commands", "--mode", "auto", "--dangerously-skip-permissions", "--model", "gemini-2.5-pro", "--print=go!"},
		},
		{
			name: "claude-code edit",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewClaudeCode(agent.PresetConfig{Model: "sonnet", Effort: "high"}, opt)
			},
			mode:      agent.ModeEdit,
			wantBin:   "claude",
			wantFlags: []string{"-p", "--disable-slash-commands", "--permission-mode", "acceptEdits", "--model", "sonnet", "--effort", "high"},
		},
		{
			name: "codex edit",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewCodex(agent.PresetConfig{Model: "o4-mini"}, opt)
			},
			mode:      agent.ModeEdit,
			wantBin:   "codex",
			wantFlags: []string{"exec", "--json", "--sandbox", "workspace-write", "--model", "o4-mini"},
		},
		{
			name: "opencode plan",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewOpenCode(agent.PresetConfig{Model: "anthropic/claude-sonnet-4"}, opt)
			},
			mode:      agent.ModePlan,
			wantBin:   "opencode",
			wantFlags: []string{"run", "--format", "json", "--agent", "plan", "--model", "anthropic/claude-sonnet-4", "go!"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var gotBin string
			var gotArgs []string
			r, err := tc.build(agent.WithExec(func(_ context.Context, _ string, _ string, name string, args ...string) ([]byte, error) {
				gotBin = name
				gotArgs = args
				return []byte(`{"result":"ok"}`), nil
			}))
			if err != nil {
				t.Fatalf("build failed: %v", err)
			}
			if _, err := r.Run(context.Background(), agent.Request{Mode: tc.mode, Prompt: "go!"}); err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if gotBin != tc.wantBin {
				t.Fatalf("bin = %q, want %q", gotBin, tc.wantBin)
			}
			for _, flag := range tc.wantFlags {
				if !slices.Contains(gotArgs, flag) {
					t.Errorf("missing expected arg %q in %v", flag, gotArgs)
				}
			}
		})
	}
}

func TestAgyAttachesPromptToPrintFlagAtEndAndDoesNotDoubleExpand(t *testing.T) {
	var gotStdin string
	var gotArgs []string
	prompt := "keep literal {{model}} and {{mode}} tokens"
	r, err := agent.NewAgy(agent.PresetConfig{Model: "gemini-2.5-pro", Effort: "high"},
		agent.WithExec(func(_ context.Context, _ string, stdin, _ string, args ...string) ([]byte, error) {
			gotStdin = stdin
			gotArgs = args
			return []byte(`{"result":"ok"}`), nil
		}))
	if err != nil {
		t.Fatalf("NewAgy failed: %v", err)
	}
	if _, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: prompt}); err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if gotStdin != "" {
		t.Fatalf("expected empty stdin when prompt is passed via --print={{prompt}}, got %q", gotStdin)
	}
	if slices.Contains(gotArgs, "--print") {
		t.Fatalf("expected no standalone --print flag that can swallow --output-format, got %v", gotArgs)
	}
	wantLast := "--print=" + prompt
	if len(gotArgs) == 0 || gotArgs[len(gotArgs)-1] != wantLast {
		t.Fatalf("last arg = %q, want %q (args=%v)", gotArgs[len(gotArgs)-1], wantLast, gotArgs)
	}
}

func TestDefaultExecSeparatesStdoutAndStderr(t *testing.T) {
	okRunner, err := agent.NewGeneric(agent.GenericConfig{
		Name:         "sh-ok",
		Binary:       "/bin/sh",
		ArgsTemplate: []string{"-c", `printf 'warning: noisy stderr\n' >&2; printf '{"conversation_id":"abc","response":"clean","usage":{"input_tokens":12,"output_tokens":4}}\n'`},
		OutputParser: "json",
	})
	if err != nil {
		t.Fatalf("NewGeneric ok failed: %v", err)
	}
	resp, err := okRunner.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "ignored"})
	if err != nil {
		t.Fatalf("Run ok failed: %v", err)
	}
	if resp.Content != "clean" {
		t.Fatalf("resp.Content = %q, want clean (raw=%q)", resp.Content, resp.Raw)
	}
	if strings.Contains(resp.Raw, "noisy stderr") {
		t.Fatalf("expected stderr excluded from stdout on exit 0, got raw=%q", resp.Raw)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 4 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}

	failRunner, err := agent.NewGeneric(agent.GenericConfig{
		Name:         "sh-fail",
		Binary:       "/bin/sh",
		ArgsTemplate: []string{"-c", `printf 'partial stdout\n'; printf 'fatal stderr detail\n' >&2; exit 2`},
		OutputParser: "json",
	})
	if err != nil {
		t.Fatalf("NewGeneric fail failed: %v", err)
	}
	_, err = failRunner.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "ignored"})
	if err == nil {
		t.Fatal("expected error on exit 2")
	}
	if !strings.Contains(err.Error(), "fatal stderr detail") {
		t.Fatalf("expected stderr in error output, got %v", err)
	}
}

func TestJSONEnvelopeSkipsLeadingLogLines(t *testing.T) {
	cases := []struct {
		name        string
		output      string
		wantContent string
		wantIn      int
		wantOut     int
	}{
		{
			name:        "single-line envelope after warning",
			output:      "w1230 warning line\nanother log line\n{\"conversation_id\":\"1\",\"response\":\"extracted\",\"usage\":{\"input_tokens\":30,\"output_tokens\":10}}\n",
			wantContent: "extracted",
			wantIn:      30,
			wantOut:     10,
		},
		{
			name: "multi-line envelope after warning",
			output: strings.Join([]string{
				"w1230 warning line",
				"{",
				`  "conversation_id": "2",`,
				`  "response": "multiline",`,
				`  "usage": {"input_tokens": 5, "output_tokens": 7}`,
				"}",
			}, "\n"),
			wantContent: "multiline",
			wantIn:      5,
			wantOut:     7,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := agent.NewGeneric(agent.GenericConfig{
				Name:         "noisy",
				Binary:       "noisy",
				OutputParser: "json",
			}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
				return []byte(tc.output), nil
			}))
			if err != nil {
				t.Fatalf("NewGeneric failed: %v", err)
			}
			resp, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "hi"})
			if err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if resp.Content != tc.wantContent || resp.Usage.InputTokens != tc.wantIn || resp.Usage.OutputTokens != tc.wantOut {
				t.Fatalf("got content=%q usage=%+v, want %q (%d/%d)", resp.Content, resp.Usage, tc.wantContent, tc.wantIn, tc.wantOut)
			}
		})
	}
}

func TestExtractContentStructuredOutputAndNestedJSON(t *testing.T) {
	cases := []struct {
		name        string
		raw         string
		wantContent string
		wantIn      int
		wantOut     int
	}{
		{
			name:        "structured_output object when response is empty",
			raw:         `{"conversation_id":"c1","status":"SUCCESS","response":"","structured_output":{"plan":"ship"},"usage":{"input_tokens":10,"output_tokens":5}}`,
			wantContent: `{"plan":"ship"}`,
			wantIn:      10,
			wantOut:     5,
		},
		{
			name:        "response as json object",
			raw:         `{"conversation_id":"c2","status":"SUCCESS","response":{"ok":true,"count":2},"usage":{"input_tokens":8,"output_tokens":3}}`,
			wantContent: `{"count":2,"ok":true}`,
			wantIn:      8,
			wantOut:     3,
		},
		{
			name:        "structured_output takes precedence over prose response",
			raw:         `{"conversation_id":"c3","status":"SUCCESS","response":"Here is the structured result:","structured_output":{"approved":true},"usage":{"input_tokens":15,"output_tokens":4}}`,
			wantContent: `{"approved":true}`,
			wantIn:      15,
			wantOut:     4,
		},
		{
			name:        "structured json array value",
			raw:         `{"status":"SUCCESS","output":[{"id":1},{"id":2}],"usage":{"input_tokens":6,"output_tokens":2}}`,
			wantContent: `[{"id":1},{"id":2}]`,
			wantIn:      6,
			wantOut:     2,
		},
		{
			name:        "real agy --output-format json --json-schema envelope",
			raw:         `{"conversation_id":"d5894eba-16ce-4b3b-9b6d-2cf00376e6d2","status":"SUCCESS","response":"{\"greeting\":\"hi\"}\n","duration_seconds":2.945567,"num_turns":1,"structured_output":{"greeting":"hi"},"json_schema":{"type":"object","properties":{"greeting":{"type":"string"}},"required":["greeting"],"additionalProperties":false},"usage":{"input_tokens":13493,"output_tokens":59,"thinking_tokens":42,"cache_read_tokens":0,"total_tokens":13552}}`,
			wantContent: `{"greeting":"hi"}`,
			wantIn:      13493,
			wantOut:     59,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := agent.NewGeneric(agent.GenericConfig{
				Name:         "structured-cli",
				Binary:       "structured-cli",
				OutputParser: "json",
			}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
				return []byte(tc.raw), nil
			}))
			if err != nil {
				t.Fatalf("NewGeneric failed: %v", err)
			}
			resp, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "hi"})
			if err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if resp.Content != tc.wantContent {
				t.Fatalf("resp.Content = %q, want %q", resp.Content, tc.wantContent)
			}
			if resp.Usage.InputTokens != tc.wantIn || resp.Usage.OutputTokens != tc.wantOut {
				t.Fatalf("resp.Usage = %+v, want in=%d out=%d", resp.Usage, tc.wantIn, tc.wantOut)
			}
		})
	}
}

func TestHealthCheckLookPath(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "fake-agent")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	okRunner, err := agent.NewGeneric(agent.GenericConfig{Name: "ok", Binary: bin})
	if err != nil {
		t.Fatal(err)
	}
	if err := okRunner.HealthCheck(context.Background()); err != nil {
		t.Fatalf("expected HealthCheck to pass for %q, got %v", bin, err)
	}

	missingRunner, err := agent.NewGeneric(agent.GenericConfig{Name: "missing", Binary: "definitely-not-installed-xyz-123"})
	if err != nil {
		t.Fatal(err)
	}
	if err := missingRunner.HealthCheck(context.Background()); err == nil {
		t.Fatal("expected HealthCheck error for missing binary")
	}
}

func TestAgentModelAccessorAndEnvelopeErrorOnExitZero(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		want string
	}{
		{
			name: "agy non-SUCCESS status envelope",
			raw:  `{"conversation_id":"c-err","status":"ERROR","response":"quota exhausted","usage":{"input_tokens":10,"output_tokens":0}}`,
			want: "quota exhausted",
		},
		{
			name: "claude is_error true envelope",
			raw:  `{"type":"result","subtype":"error_during_execution","is_error":true,"result":"API Error: 529 overloaded","usage":{"input_tokens":5,"output_tokens":0}}`,
			want: "529 overloaded",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var events []meter.CallEvent
			r, err := agent.NewAgy(agent.PresetConfig{
				Name:  "agy-nav",
				Model: "gemini-2.5-pro",
				Observer: meter.ObserverFunc(func(_ context.Context, ev meter.CallEvent) {
					events = append(events, ev)
				}),
			}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
				return []byte(tc.raw), nil
			}))
			if err != nil {
				t.Fatalf("NewAgy: %v", err)
			}
			if r.Model() != "gemini-2.5-pro" {
				t.Fatalf("Model() = %q, want gemini-2.5-pro", r.Model())
			}
			_, err = r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "review"})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q on exit-0 error envelope, got %v", tc.want, err)
			}
			if len(events) != 1 || events[0].Error == "" {
				t.Fatalf("expected metered error event, got %+v", events)
			}
		})
	}

	// Non-error statuses in NDJSON progress streams and domain payloads must not false-positive.
	t.Run("ndjson intermediate progress statuses succeed", func(t *testing.T) {
		ndjson := strings.Join([]string{
			`{"type":"turn.started","status":"in_progress"}`,
			`{"type":"item.updated","status":"running"}`,
			`{"type":"item.completed","item":{"type":"agent_message","text":"all done"}}`,
			`{"type":"turn.completed","status":"completed","usage":{"input_tokens":10,"output_tokens":5}}`,
		}, "\n")
		r, err := agent.NewCodex(agent.PresetConfig{Model: "o4-mini"}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
			return []byte(ndjson), nil
		}))
		if err != nil {
			t.Fatalf("NewCodex: %v", err)
		}
		resp, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "go"})
		if err != nil {
			t.Fatalf("expected intermediate NDJSON statuses to succeed, got %v", err)
		}
		if resp.Content != "all done" {
			t.Fatalf("resp.Content = %q, want all done", resp.Content)
		}
	})

	t.Run("domain json with non-error status field succeeds", func(t *testing.T) {
		r, err := agent.NewGeneric(agent.GenericConfig{
			Name:         "domain-cli",
			Binary:       "domain-cli",
			OutputParser: "json",
		}, agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
			return []byte(`{"status":"PASS","result":"verified"}`), nil
		}))
		if err != nil {
			t.Fatalf("NewGeneric: %v", err)
		}
		resp, err := r.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "check"})
		if err != nil {
			t.Fatalf("expected non-error domain status PASS to succeed, got %v", err)
		}
		if resp.Content != "verified" {
			t.Fatalf("resp.Content = %q, want verified", resp.Content)
		}
	})
}

func TestAgyPlanOmitsModeFlagAndClaudeUsesInlineJSONSchema(t *testing.T) {
	var agyPlanArgs, agyEditArgs []string
	agyRunner, err := agent.NewAgy(agent.PresetConfig{Model: "gemini-2.5-pro"},
		agent.WithExec(func(_ context.Context, _ string, _ string, _ string, args ...string) ([]byte, error) {
			if agyPlanArgs == nil {
				agyPlanArgs = slices.Clone(args)
			} else {
				agyEditArgs = slices.Clone(args)
			}
			return []byte(`{"status":"SUCCESS","result":"ok"}`), nil
		}))
	if err != nil {
		t.Fatalf("NewAgy: %v", err)
	}
	if _, err := agyRunner.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "plan"}); err != nil {
		t.Fatalf("agy plan Run: %v", err)
	}
	if slices.Contains(agyPlanArgs, "--mode") {
		t.Fatalf("expected agy ModePlan to omit --mode (avoiding interactive plan pause), got %v", agyPlanArgs)
	}
	if !slices.Contains(agyPlanArgs, "--sandbox") {
		t.Fatalf("expected agy ModePlan to run with --sandbox, got %v", agyPlanArgs)
	}

	if _, err := agyRunner.Run(context.Background(), agent.Request{Mode: agent.ModeEdit, Prompt: "edit"}); err != nil {
		t.Fatalf("agy edit Run: %v", err)
	}
	if slices.Contains(agyEditArgs, "--sandbox") {
		t.Fatalf("expected agy ModeEdit to omit --sandbox so worktree test commands can run, got %v", agyEditArgs)
	}
	if !slices.Contains(agyEditArgs, "--dangerously-skip-permissions") || !slices.Contains(agyEditArgs, "auto") {
		t.Fatalf("expected agy ModeEdit to pass --mode auto --dangerously-skip-permissions, got %v", agyEditArgs)
	}

	var claudeArgs []string
	claudeRunner, err := agent.NewClaudeCode(agent.PresetConfig{Model: "sonnet"},
		agent.WithExec(func(_ context.Context, _ string, _ string, _ string, args ...string) ([]byte, error) {
			claudeArgs = slices.Clone(args)
			return []byte(`{"result":"{\"ok\":true}"}`), nil
		}))
	if err != nil {
		t.Fatalf("NewClaudeCode: %v", err)
	}
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"ok": map[string]any{"type": "boolean"}},
		"required":   []string{"ok"},
	}
	if _, err := claudeRunner.Run(context.Background(), agent.Request{
		Mode:       agent.ModePlan,
		Prompt:     "check",
		JSONSchema: schema,
	}); err != nil {
		t.Fatalf("claude Run: %v", err)
	}
	idx := slices.Index(claudeArgs, "--json-schema")
	if idx < 0 || idx+1 >= len(claudeArgs) {
		t.Fatalf("expected --json-schema in claude args, got %v", claudeArgs)
	}
	var parsedSchema map[string]any
	if err := json.Unmarshal([]byte(claudeArgs[idx+1]), &parsedSchema); err != nil {
		t.Fatalf("expected inline JSON string after --json-schema (not file path), got %q: %v", claudeArgs[idx+1], err)
	}
}

func TestInstalledCLIFlagContracts(t *testing.T) {
	checks := []struct {
		binary string
		flags  []string
	}{
		{
			binary: "agy",
			flags:  []string{"--output-format", "--sandbox", "--disable-slash-commands", "--mode", "--dangerously-skip-permissions", "--model", "--effort", "--print-timeout", "--json-schema", "--print"},
		},
		{
			binary: "claude",
			flags:  []string{"--print", "--output-format", "--disable-slash-commands", "--permission-mode", "--model", "--effort", "--json-schema"},
		},
	}

	for _, tc := range checks {
		t.Run(tc.binary, func(t *testing.T) {
			path, err := exec.LookPath(tc.binary)
			if err != nil {
				t.Skipf("%s not installed on PATH", tc.binary)
			}
			out, err := exec.Command(path, "--help").CombinedOutput()
			if err != nil {
				t.Skipf("%s --help unavailable in current environment: %v", tc.binary, err)
			}
			helpText := string(out)
			for _, flag := range tc.flags {
				if !strings.Contains(helpText, flag) {
					t.Errorf("%s --help does not advertise preset flag %q", tc.binary, flag)
				}
			}
		})
	}
}
