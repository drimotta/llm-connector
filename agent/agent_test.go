package agent_test

import (
	"context"
	"errors"
	"os"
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
			wantFlags: []string{"--output-format", "json", "--mode", "plan", "--model", "gemini-2.5-pro", "--effort", "high", "--print=go!"},
		},
		{
			name: "claude-code edit",
			build: func(opt agent.Option) (*agent.Runner, error) {
				return agent.NewClaudeCode(agent.PresetConfig{Model: "sonnet"}, opt)
			},
			mode:      agent.ModeEdit,
			wantBin:   "claude",
			wantFlags: []string{"-p", "--permission-mode", "acceptEdits", "--model", "sonnet"},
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
			wantFlags: []string{"run", "--format", "json", "--model", "anthropic/claude-sonnet-4", "go!"},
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
