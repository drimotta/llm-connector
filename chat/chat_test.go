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
			_, _ = w.Write([]byte(`{"models":[{"name":"qwen2.5-coder:14b"}]}`))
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

	temp := 0.1
	resp, err := chat.Complete(context.Background(), p, chat.PromptRequest{
		SystemPrompt: "json only",
		UserPrompt:   "ping",
		JSONMode:     true,
		Temperature:  &temp,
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

func TestOllamaHealthCheckVerifiesConfiguredModel(t *testing.T) {
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/tags" {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(`{"models":[{"name":"qwen3-coder:30b"},{"name":"llama3.2:latest"}]}`))
	})

	exact, err := chat.NewOllama(chat.OllamaConfig{
		Name:       "exact",
		Model:      "qwen3-coder:30b",
		HTTPClient: hc,
		LocalOnly:  true,
	})
	if err != nil {
		t.Fatalf("NewOllama exact: %v", err)
	}
	if err := exact.HealthCheck(context.Background()); err != nil {
		t.Fatalf("expected exact model match to pass HealthCheck, got %v", err)
	}

	implicitLatest, err := chat.NewOllama(chat.OllamaConfig{
		Name:       "latest",
		Model:      "llama3.2",
		HTTPClient: hc,
		LocalOnly:  true,
	})
	if err != nil {
		t.Fatalf("NewOllama latest: %v", err)
	}
	if err := implicitLatest.HealthCheck(context.Background()); err != nil {
		t.Fatalf("expected implicit :latest match to pass HealthCheck, got %v", err)
	}

	missing, err := chat.NewOllama(chat.OllamaConfig{
		Name:       "missing",
		Model:      "qwen2.5-coder:14b",
		HTTPClient: hc,
		LocalOnly:  true,
	})
	if err != nil {
		t.Fatalf("NewOllama missing: %v", err)
	}
	err = missing.HealthCheck(context.Background())
	if err == nil || !strings.Contains(err.Error(), "qwen2.5-coder:14b") {
		t.Fatalf("expected missing model error mentioning qwen2.5-coder:14b, got %v", err)
	}
}

func TestOllamaChatForwardsToolNameAndUniqueCallIDs(t *testing.T) {
	var seenBodies []map[string]any
	turn := 0
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode body: %v", err)
		}
		seenBodies = append(seenBodies, body)
		turn++
		_, _ = w.Write([]byte(`{
			"model": "qwen3-coder:30b",
			"message": {
				"role": "assistant",
				"content": "",
				"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "main.go"}}}]
			},
			"prompt_eval_count": 10,
			"eval_count": 5
		}`))
	})

	p, err := chat.NewOllama(chat.OllamaConfig{
		Model:      "qwen3-coder:30b",
		LocalOnly:  true,
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewOllama: %v", err)
	}

	resp1, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages: []chat.Message{{Role: chat.RoleUser, Content: "inspect main.go"}},
	})
	if err != nil {
		t.Fatalf("turn 1 Chat: %v", err)
	}
	if len(resp1.ToolCalls) != 1 || resp1.ToolCalls[0].ID == "" {
		t.Fatalf("expected 1 tool call with ID, got %+v", resp1.ToolCalls)
	}

	// Second turn omits ToolName on RoleTool and relies on ToolCallID resolution
	// (while also testing explicit ToolName when supplied).
	resp2, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages: []chat.Message{
			{Role: chat.RoleUser, Content: "inspect main.go"},
			{Role: chat.RoleAssistant, ToolCalls: resp1.ToolCalls},
			{Role: chat.RoleTool, ToolCallID: resp1.ToolCalls[0].ID, Content: "package main"},
		},
	})
	if err != nil {
		t.Fatalf("turn 2 Chat: %v", err)
	}
	if len(resp2.ToolCalls) != 1 || resp2.ToolCalls[0].ID == resp1.ToolCalls[0].ID {
		t.Fatalf("expected distinct tool call IDs across turns, got %q and %q", resp1.ToolCalls[0].ID, resp2.ToolCalls[0].ID)
	}

	msgs, _ := seenBodies[1]["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("expected 3 messages in turn 2 payload, got %d", len(msgs))
	}
	toolMsg, _ := msgs[2].(map[string]any)
	if toolMsg["tool_name"] != "read_file" {
		t.Fatalf("expected RoleTool message to carry tool_name=read_file, got %+v", toolMsg)
	}
}

func TestCompleteOmitsTemperatureWhenNil(t *testing.T) {
	var gotBody map[string]any
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{"model":"gpt-4.1","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`))
	})
	p, err := chat.NewOpenAICompat(chat.OpenAICompatConfig{
		Model:      "gpt-4.1",
		Endpoint:   "https://openai.test/v1",
		APIKey:     "sk-test",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewOpenAICompat: %v", err)
	}
	if _, err := chat.Complete(context.Background(), p, chat.PromptRequest{
		UserPrompt: "hello",
	}); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if _, exists := gotBody["temperature"]; exists {
		t.Fatalf("expected temperature omitted when PromptRequest.Temperature is nil, got %#v", gotBody["temperature"])
	}
}

func TestAnthropicChatStructuredOutputAndJSONMode(t *testing.T) {
	var gotBody map[string]any
	mode := "schema"
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		gotBody = nil
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		if mode == "schema" {
			_, _ = w.Write([]byte(`{
				"model": "claude-sonnet-4-20250514",
				"content": [
					{"type": "tool_use", "id": "tu_struct", "name": "__structured_output", "input": {"verdict": "APPROVE", "score": 5}},
					{"type": "text", "text": "Trailing conversational note that must not corrupt JSON."}
				],
				"usage": {"input_tokens": 25, "output_tokens": 12}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"model": "claude-sonnet-4-20250514",
			"content": [{"type": "text", "text": "{\"ok\":true}"}],
			"usage": {"input_tokens": 15, "output_tokens": 6}
		}`))
	})

	p, err := chat.NewAnthropic(chat.AnthropicConfig{
		Model:      "claude-sonnet-4-20250514",
		Endpoint:   "https://anthropic.test",
		APIKey:     "sk-ant-test",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewAnthropic: %v", err)
	}

	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"verdict": map[string]any{"type": "string"},
			"score":   map[string]any{"type": "integer"},
		},
		"required": []string{"verdict", "score"},
	}
	resp, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages:   []chat.Message{{Role: chat.RoleUser, Content: "review"}},
		JSONSchema: schema,
	})
	if err != nil {
		t.Fatalf("Anthropic JSONSchema Chat: %v", err)
	}
	if len(resp.ToolCalls) != 0 {
		t.Fatalf("expected synthetic structured-output tool call hidden from ToolCalls, got %+v", resp.ToolCalls)
	}
	var decoded map[string]any
	if err := json.Unmarshal([]byte(resp.Content), &decoded); err != nil || decoded["verdict"] != "APPROVE" {
		t.Fatalf("expected structured JSON in Content, got %q (err=%v)", resp.Content, err)
	}
	tcChoice, _ := gotBody["tool_choice"].(map[string]any)
	if tcChoice["type"] != "tool" || tcChoice["name"] != "__structured_output" {
		t.Fatalf("expected forced tool_choice on __structured_output, got %#v", gotBody["tool_choice"])
	}

	mode = "json_mode"
	if _, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages: []chat.Message{{Role: chat.RoleUser, Content: "emit json"}},
		JSONMode: true,
	}); err != nil {
		t.Fatalf("Anthropic JSONMode Chat: %v", err)
	}
	sysText, _ := gotBody["system"].(string)
	if !strings.Contains(strings.ToLower(sysText), "json") {
		t.Fatalf("expected JSON-only system instruction in JSONMode, got %q", sysText)
	}
}

func TestGeminiChatSanitizesUnsupportedSchemaKeywords(t *testing.T) {
	var gotBody map[string]any
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"{\"verdict\":\"APPROVE\"}"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`))
	})
	p, err := chat.NewGemini(chat.GeminiConfig{
		Model:      "gemini-2.5-pro",
		Endpoint:   "https://gemini.test",
		APIKey:     "gem-key",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewGemini: %v", err)
	}

	callerSchema := map[string]any{
		"$schema":              "https://json-schema.org/draft/2020-12/schema",
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"default": map[string]any{
				"type":    "string",
				"default": "fallback",
			},
			"examples": map[string]any{
				"type":     "array",
				"examples": []string{"ex1"},
				"items":    map[string]any{"type": "string"},
			},
			"nested": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"verdict": map[string]any{"type": "string"},
				},
			},
			"items_list": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
				},
			},
		},
	}

	if _, err := p.Chat(context.Background(), chat.ChatRequest{
		Messages:   []chat.Message{{Role: chat.RoleUser, Content: "hi"}},
		JSONSchema: callerSchema,
	}); err != nil {
		t.Fatalf("Gemini Chat: %v", err)
	}

	// Caller map must not be mutated.
	if _, ok := callerSchema["additionalProperties"]; !ok {
		t.Fatal("caller JSONSchema map was mutated in place")
	}

	genCfg, _ := gotBody["generationConfig"].(map[string]any)
	wireSchema, _ := genCfg["responseSchema"].(map[string]any)
	rawWire, _ := json.Marshal(wireSchema)
	if strings.Contains(string(rawWire), "additionalProperties") || strings.Contains(string(rawWire), "$schema") {
		t.Fatalf("expected unsupported Gemini schema keywords stripped, got %s", string(rawWire))
	}
	props, _ := wireSchema["properties"].(map[string]any)
	defProp, hasDef := props["default"].(map[string]any)
	exProp, hasEx := props["examples"].(map[string]any)
	if !hasDef || !hasEx {
		t.Fatalf("expected user-defined properties named 'default' and 'examples' preserved, got %#v", props)
	}
	if _, leaked := defProp["default"]; leaked {
		t.Fatalf("expected schema keyword 'default' stripped inside property schema, got %#v", defProp)
	}
	if _, leaked := exProp["examples"]; leaked {
		t.Fatalf("expected schema keyword 'examples' stripped inside property schema, got %#v", exProp)
	}
}
