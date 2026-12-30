package registry_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"softwares.drimotta.dev/llm-connector/agent"
	"softwares.drimotta.dev/llm-connector/chat"
	"softwares.drimotta.dev/llm-connector/config"
	"softwares.drimotta.dev/llm-connector/meter"
	"softwares.drimotta.dev/llm-connector/policy"
	"softwares.drimotta.dev/llm-connector/registry"
)

func mockClient(body string) *http.Client {
	return &http.Client{
		Transport: rtFunc(func(req *http.Request) (*http.Response, error) {
			rec := httptest.NewRecorder()
			rec.WriteHeader(http.StatusOK)
			_, _ = rec.WriteString(body)
			res := rec.Result()
			res.Request = req
			return res, nil
		}),
	}
}

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestRegistryPrivacyEnvAndMeterWiring(t *testing.T) {
	cfg := config.ProvidersFile{
		Default: "claude",
		Providers: map[string]config.ProviderProfile{
			"claude": {
				Kind:      "anthropic",
				Model:     "claude-sonnet-4-20250514",
				APIKeyEnv: "ANTHROPIC_API_KEY",
			},
			"local": {
				Kind:     "ollama",
				Model:    "qwen2.5-coder:14b",
				Endpoint: "http://127.0.0.1:11434",
				Timeout:  "45s",
			},
			"local-emb": {
				Kind:       "ollama",
				Model:      "nomic-embed-text",
				Endpoint:   "http://127.0.0.1:11434",
				Dimensions: 2,
			},
			"coder": {
				Kind:   "claude-code",
				Model:  "sonnet",
				Effort: "high",
			},
			"custom": {
				Kind:         "extcli",
				Command:      "my-cli",
				Args:         []string{"--mode", "{{mode}}"},
				OutputParser: "text",
			},
		},
	}

	// Remote blocked when AllowRemote is false.
	_, err := registry.BuildChat(cfg, "claude", registry.Options{
		AllowRemote: false,
		EnvLookup:   func(string) (string, bool) { return "sk-test", true },
	})
	if !errors.Is(err, policy.ErrRemoteBlocked) {
		t.Fatalf("expected ErrRemoteBlocked, got %v", err)
	}

	// Missing required API key env fails clearly.
	_, err = registry.BuildChat(cfg, "claude", registry.Options{
		AllowRemote: true,
		EnvLookup:   func(string) (string, bool) { return "", false },
	})
	if err == nil {
		t.Fatal("expected missing env var error")
	}

	// Local ollama succeeds without AllowRemote and wires observer automatically.
	mm := meter.NewMemoryMeter()
	p, err := registry.BuildChat(cfg, "local", registry.Options{
		HTTPClient: mockClient(`{"model":"qwen2.5-coder:14b","message":{"content":"ok"},"prompt_eval_count":7,"eval_count":3}`),
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("BuildChat local failed: %v", err)
	}
	if _, err := chat.Complete(context.Background(), p, chat.PromptRequest{UserPrompt: "hi"}); err != nil {
		t.Fatalf("Complete failed: %v", err)
	}
	if mm.Snapshot().Total.Usage.TotalTokens != 10 {
		t.Fatalf("expected 10 metered tokens, got %+v", mm.Snapshot())
	}

	// BuildEmbedder works for ollama and rejects mismatched kinds.
	emb, err := registry.BuildEmbedder(cfg, "local-emb", registry.Options{
		HTTPClient: mockClient(`{"embeddings":[[0.1,0.2]],"prompt_eval_count":4}`),
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("BuildEmbedder failed: %v", err)
	}
	if _, err := emb.Embed(context.Background(), []string{"hello"}); err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if _, err := registry.BuildEmbedder(cfg, "claude", registry.Options{AllowRemote: true, EnvLookup: func(string) (string, bool) { return "k", true }}); err == nil {
		t.Fatal("expected kind mismatch error for BuildEmbedder(anthropic)")
	}
	if _, err := registry.BuildEmbedder(cfg, "coder", registry.Options{AllowRemote: true}); err == nil {
		t.Fatal("expected kind mismatch error for BuildEmbedder(claude-code)")
	}

	// BuildAgent enforces privacy and wires observer + ExecFunc option.
	if _, err := registry.BuildAgent(cfg, "coder", registry.Options{AllowRemote: false}); !errors.Is(err, policy.ErrRemoteBlocked) {
		t.Fatalf("expected ErrRemoteBlocked for BuildAgent, got %v", err)
	}
	ar, err := registry.BuildAgent(cfg, "coder", registry.Options{
		AllowRemote: true,
		Observer:    mm,
		AgentOptions: []agent.Option{
			agent.WithExec(func(_ context.Context, _ string, _ string, _ string, _ ...string) ([]byte, error) {
				return []byte(`{"result":"ok","usage":{"input_tokens":20,"output_tokens":5}}`), nil
			}),
		},
	})
	if err != nil {
		t.Fatalf("BuildAgent coder failed: %v", err)
	}
	if _, err := ar.Run(context.Background(), agent.Request{Mode: agent.ModePlan, Prompt: "check"}); err != nil {
		t.Fatalf("agent Run failed: %v", err)
	}

	// Custom extcli builds cleanly.
	if _, err := registry.BuildAgent(cfg, "custom", registry.Options{AllowRemote: true}); err != nil {
		t.Fatalf("BuildAgent custom failed: %v", err)
	}

	snap := mm.Snapshot()
	if snap.Total.Calls != 3 || snap.Total.Usage.TotalTokens != 39 {
		t.Fatalf("expected 3 calls & 39 total tokens across chat+embed+agent, got %+v", snap)
	}
}
