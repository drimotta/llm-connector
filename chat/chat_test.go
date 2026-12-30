package chat_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"softwares.drimotta.dev/llm-connector/chat"
	"softwares.drimotta.dev/llm-connector/meter"
)

func newMockClient(h http.HandlerFunc) *http.Client {
	return &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			res := rec.Result()
			res.Request = req
			return res, nil
		}),
	}
}

type roundTripFunc func(req *http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestOllamaChatHealthAndMeter(t *testing.T) {
	var gotBody map[string]any
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"models":[]}`))
		case "/api/chat":
			if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
				t.Errorf("decode body: %v", err)
			}
			_, _ = w.Write([]byte(`{
				"model": "qwen2.5-coder:14b",
				"message": {
					"role": "assistant",
					"content": "ok",
					"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.go"}}}]
				},
				"prompt_eval_count": 42,
				"eval_count": 11
			}`))
		default:
			http.NotFound(w, r)
		}
	})

	mm := meter.NewMemoryMeter()
	seed := 7
	temp := 0.2
	p, err := chat.NewOllama(chat.OllamaConfig{
		Name:       "local-ollama",
		Model:      "qwen2.5-coder:14b",
		Endpoint:   "http://127.0.0.1:11434",
		LocalOnly:  true,
		NumCtx:     32768,
		Seed:       &seed,
		HTTPClient: hc,
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("NewOllama failed: %v", err)
	}
	if err := p.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}

	resp, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages:    []chat.Message{{Role: chat.RoleUser, Content: "hello"}},
		Tools:       []chat.ToolDef{{Name: "read_file", Description: "read", Parameters: map[string]any{"type": "object"}}},
		JSONSchema:  map[string]any{"type": "object"},
		Temperature: &temp,
		MaxTokens:   256,
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if resp.CallID == "" || resp.Content != "ok" || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "read_file" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if resp.Usage.InputTokens != 42 || resp.Usage.OutputTokens != 11 || resp.Usage.TotalTokens != 53 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
	opts, _ := gotBody["options"].(map[string]any)
	if int(opts["num_ctx"].(float64)) != 32768 || int(opts["seed"].(float64)) != 7 {
		t.Fatalf("expected num_ctx and seed in options, got %+v", opts)
	}
	if _, ok := gotBody["format"].(map[string]any); !ok {
		t.Fatalf("expected JSON schema format object, got %#v", gotBody["format"])
	}
	snap := mm.Snapshot()
	if snap.Total.Calls != 1 || snap.Total.Usage.TotalTokens != 53 {
		t.Fatalf("unexpected meter snapshot: %+v", snap)
	}
}

func TestOllamaRejectsNonLoopbackWhenLocalOnly(t *testing.T) {
	_, err := chat.NewOllama(chat.OllamaConfig{
		Model:     "qwen2.5-coder:14b",
		Endpoint:  "https://remote.example.com",
		LocalOnly: true,
	})
	if err == nil {
		t.Fatal("expected loopback validation error")
	}
}

func TestAnthropicChatToolsUsageAndErrorSanitization(t *testing.T) {
	var gotKey, gotVer string
	var gotBody map[string]any
	status := http.StatusOK
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-api-key")
		gotVer = r.Header.Get("anthropic-version")
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		if status != http.StatusOK {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(`{"error":"bad key sk-ant-secret-xyz"}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "claude-sonnet-4-20250514",
			"content": [
				{"type": "text", "text": "thinking..."},
				{"type": "tool_use", "id": "tu_1", "name": "grep", "input": {"q": "foo"}}
			],
			"usage": {"input_tokens": 100, "output_tokens": 30, "cache_read_input_tokens": 40}
		}`))
	})

	var events []meter.CallEvent
	obs := meter.ObserverFunc(func(_ context.Context, ev meter.CallEvent) {
		events = append(events, ev)
	})
	p, err := chat.NewAnthropic(chat.AnthropicConfig{
		Name:       "claude-api",
		Model:      "claude-sonnet-4-20250514",
		Endpoint:   "https://anthropic.test",
		APIKey:     "sk-ant-secret-xyz",
		HTTPClient: hc,
		Observer:   obs,
	})
	if err != nil {
		t.Fatalf("NewAnthropic failed: %v", err)
	}
	if err := p.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}

	resp, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages: []chat.Message{
			{Role: chat.RoleSystem, Content: "be terse"},
			{Role: chat.RoleUser, Content: "hi"},
			{Role: chat.RoleAssistant, ToolCalls: []chat.ToolCall{{ID: "tu_0", Name: "ls", Arguments: map[string]any{}}}},
			{Role: chat.RoleTool, ToolCallID: "tu_0", Content: "a.go"},
		},
		Tools: []chat.ToolDef{{Name: "grep", Description: "search", Parameters: map[string]any{"type": "object"}}},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if gotKey != "sk-ant-secret-xyz" || gotVer != "2023-06-01" {
		t.Fatalf("unexpected headers: key=%q ver=%q", gotKey, gotVer)
	}
	if gotBody["system"] != "be terse" {
		t.Fatalf("expected system lifted to top level, got %#v", gotBody["system"])
	}
	if resp.Content != "thinking..." || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].ID != "tu_1" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if resp.Usage.CachedInputTokens != 40 || resp.Usage.TotalTokens != 130 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}

	status = http.StatusUnauthorized
	_, err = p.Chat(context.Background(), chat.ChatRequest{Messages: []chat.Message{{Role: chat.RoleUser, Content: "fail"}}})
	if err == nil {
		t.Fatal("expected error on HTTP 401")
	}
	if strings.Contains(err.Error(), "sk-ant-secret-xyz") {
		t.Fatalf("error leaked API key: %v", err)
	}
	if len(events) != 2 || events[1].Error == "" || strings.Contains(events[1].Error, "sk-ant-secret-xyz") {
		t.Fatalf("audit event missing or leaked secret: %+v", events)
	}
}

func TestGeminiHeaderAuthToolsAndHealth(t *testing.T) {
	var gotHeaderKey, gotQueryKey, gotPath string
	var gotBody map[string]any
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		gotHeaderKey = r.Header.Get("x-goog-api-key")
		gotQueryKey = r.URL.Query().Get("key")
		gotPath = r.URL.Path
		if r.Method == http.MethodGet {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{}`))
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [
						{"text": "done"},
						{"functionCall": {"name": "search", "args": {"q": "x"}}}
					]
				}
			}],
			"usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "cachedContentTokenCount": 12}
		}`))
	})

	mm := meter.NewMemoryMeter()
	p, err := chat.NewGemini(chat.GeminiConfig{
		Name:       "gemini-api",
		Model:      "gemini-2.5-pro",
		Endpoint:   "https://gemini.test",
		APIKey:     "gem-secret-999",
		HTTPClient: hc,
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("NewGemini failed: %v", err)
	}
	if err := p.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}
	if gotHeaderKey != "gem-secret-999" || gotQueryKey != "" {
		t.Fatalf("expected API key strictly in x-goog-api-key header, header=%q query=%q", gotHeaderKey, gotQueryKey)
	}

	resp, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages: []chat.Message{
			{Role: chat.RoleSystem, Content: "sys"},
			{Role: chat.RoleUser, Content: "u"},
			{Role: chat.RoleTool, ToolName: "search", Content: "res"},
		},
		Tools:    []chat.ToolDef{{Name: "search", Description: "d", Parameters: map[string]any{"type": "object"}}},
		JSONMode: true,
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if gotPath != "/v1beta/models/gemini-2.5-pro:generateContent" {
		t.Fatalf("unexpected path: %q", gotPath)
	}
	if gotQueryKey != "" || gotHeaderKey != "gem-secret-999" {
		t.Fatalf("key leaked to query string or missing from header")
	}
	if resp.Content != "done" || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "search" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if resp.Usage.InputTokens != 50 || resp.Usage.OutputTokens != 20 || resp.Usage.CachedInputTokens != 12 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
	if mm.Snapshot().Total.Calls != 1 {
		t.Fatalf("expected 1 metered call")
	}
}

func TestOpenAICompatNormalizationAndCompleteHelper(t *testing.T) {
	var gotAuth, gotPath string
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotPath = r.URL.Path
		if r.Method == http.MethodGet {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"data":[]}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "gpt-4.1",
			"choices": [{
				"message": {
					"content": "{\"ok\":true}",
					"tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "ping", "arguments": "{\"host\":\"a\"}"}}]
				}
			}],
			"usage": {"prompt_tokens": 30, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5}}
		}`))
	})

	mm := meter.NewMemoryMeter()
	p, err := chat.NewOpenAICompat(chat.OpenAICompatConfig{
		Name:       "openai",
		Model:      "gpt-4.1",
		Endpoint:   "https://openai.test/v1",
		APIKey:     "sk-openai-test",
		HTTPClient: hc,
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("NewOpenAICompat failed: %v", err)
	}
	if err := p.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}
	if gotPath != "/v1/models" {
		t.Fatalf("health path = %q, want /v1/models", gotPath)
	}

	resp, err := chat.Complete(context.Background(), p, chat.PromptRequest{
		SystemPrompt: "json only",
		UserPrompt:   "ping",
		JSONMode:     true,
		Temperature:  0.1,
		MaxTokens:    128,
	})
	if err != nil {
		t.Fatalf("Complete failed: %v", err)
	}
	if gotPath != "/v1/chat/completions" || gotAuth != "Bearer sk-openai-test" {
		t.Fatalf("unexpected path=%q auth=%q", gotPath, gotAuth)
	}
	if resp.Content != `{"ok":true}` || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Arguments["host"] != "a" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if resp.Usage.CachedInputTokens != 5 || resp.Usage.TotalTokens != 40 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
	if mm.Snapshot().Total.Calls != 1 {
		t.Fatalf("expected 1 metered call")
	}
}
