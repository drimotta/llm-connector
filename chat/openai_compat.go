package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
	"softwares.drimotta.dev/llm-connector/policy"
)

const defaultOpenAIEndpoint = "https://api.openai.com/v1"

// OpenAICompatConfig configures an OpenAI, vLLM, LM Studio, or compatible
// /v1/chat/completions adapter.
type OpenAICompatConfig struct {
	Name       string
	Model      string
	Endpoint   string
	APIKey     string
	LocalOnly  bool
	HTTPClient *http.Client
	Observer   meter.Observer
}

// OpenAICompat implements Provider for OpenAI-compatible HTTP APIs.
type OpenAICompat struct {
	base baseClient
}

// NewOpenAICompat constructs an OpenAI-compatible chat provider.
// Endpoints without a /v1 suffix have /v1 appended so callers can supply either
// the server root or the versioned API prefix.
func NewOpenAICompat(cfg OpenAICompatConfig) (*OpenAICompat, error) {
	name := firstNonEmpty(cfg.Name, "openai-compat")
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return nil, fmt.Errorf("openai-compat requires a model name")
	}
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = defaultOpenAIEndpoint
	}
	if err := policy.ValidateLocalEndpoint(name, endpoint, cfg.LocalOnly); err != nil {
		return nil, err
	}
	if !strings.HasSuffix(endpoint, "/v1") {
		endpoint += "/v1"
	}
	return &OpenAICompat{
		base: baseClient{
			name:      name,
			kind:      "openai-compat",
			model:     model,
			endpoint:  endpoint,
			apiKey:    strings.TrimSpace(cfg.APIKey),
			localOnly: cfg.LocalOnly,
			client:    defaultClient(cfg.HTTPClient),
			observer:  cfg.Observer,
		},
	}, nil
}

func (o *OpenAICompat) Name() string    { return o.base.name }
func (o *OpenAICompat) Model() string   { return o.base.model }
func (o *OpenAICompat) LocalOnly() bool { return o.base.localOnly }

func (o *OpenAICompat) headers() map[string]string {
	if o.base.apiKey == "" {
		return nil
	}
	return map[string]string{"Authorization": "Bearer " + o.base.apiKey}
}

// HealthCheck verifies the OpenAI-compatible server responds on /v1/models.
func (o *OpenAICompat) HealthCheck(ctx context.Context) error {
	return o.base.getOK(ctx, o.base.endpoint+"/models", o.headers())
}

// Chat sends a request to /v1/chat/completions and emits a meter.CallEvent.
func (o *OpenAICompat) Chat(ctx context.Context, req ChatRequest) (resp ChatResponse, err error) {
	callID := meter.NewCallID()
	started := time.Now().UTC()
	defer func() {
		resp.CallID = callID
		resp.Duration = time.Since(started)
		o.base.emit(ctx, callID, started, resp, err)
	}()

	msgs := make([]map[string]any, 0, len(req.Messages))
	for _, m := range req.Messages {
		if m.Role == RoleTool {
			msgs = append(msgs, map[string]any{
				"role":         "tool",
				"tool_call_id": m.ToolCallID,
				"content":      m.Content,
			})
			continue
		}
		om := map[string]any{"role": string(m.Role), "content": m.Content}
		if len(m.ToolCalls) > 0 {
			tcs := make([]map[string]any, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				argJSON, _ := json.Marshal(tc.Arguments)
				tcs = append(tcs, map[string]any{
					"id":   tc.ID,
					"type": "function",
					"function": map[string]any{
						"name":      tc.Name,
						"arguments": string(argJSON),
					},
				})
			}
			om["tool_calls"] = tcs
		}
		msgs = append(msgs, om)
	}

	payload := map[string]any{
		"model":    o.base.model,
		"messages": msgs,
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.MaxTokens > 0 {
		payload["max_tokens"] = req.MaxTokens
	}
	if req.Seed != nil {
		payload["seed"] = *req.Seed
	}
	if len(req.JSONSchema) > 0 {
		payload["response_format"] = map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "response",
				"schema": req.JSONSchema,
			},
		}
	} else if req.JSONMode {
		payload["response_format"] = map[string]string{"type": "json_object"}
	}
	if len(req.Tools) > 0 {
		tools := make([]map[string]any, 0, len(req.Tools))
		for _, td := range req.Tools {
			tools = append(tools, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        td.Name,
					"description": td.Description,
					"parameters":  td.Parameters,
				},
			})
		}
		payload["tools"] = tools
	}

	var parsed struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if err := o.base.postJSON(ctx, o.base.endpoint+"/chat/completions", o.headers(), payload, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("openai-compat: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return ChatResponse{}, fmt.Errorf("openai-compat returned no choices")
	}

	choice := parsed.Choices[0].Message
	out := ChatResponse{
		Content: choice.Content,
		Model:   firstNonEmpty(parsed.Model, o.base.model),
		Usage: meter.Usage{
			InputTokens:       parsed.Usage.PromptTokens,
			OutputTokens:      parsed.Usage.CompletionTokens,
			CachedInputTokens: parsed.Usage.PromptTokensDetails.CachedTokens,
		}.Normalize(),
	}
	for _, tc := range choice.ToolCalls {
		var args map[string]any
		if strings.TrimSpace(tc.Function.Arguments) != "" {
			_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
		}
		out.ToolCalls = append(out.ToolCalls, ToolCall{
			ID:        tc.ID,
			Name:      tc.Function.Name,
			Arguments: args,
		})
	}
	return out, nil
}
