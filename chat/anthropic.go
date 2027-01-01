package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

const (
	defaultAnthropicEndpoint = "https://api.anthropic.com"
	anthropicStructuredTool  = "__structured_output"
)

// AnthropicConfig configures an Anthropic Messages API adapter.
type AnthropicConfig struct {
	Name       string
	Model      string
	Endpoint   string
	APIKey     string
	HTTPClient *http.Client
	Observer   meter.Observer
}

// Anthropic implements Provider against Anthropic's /v1/messages API.
type Anthropic struct {
	base baseClient
}

// NewAnthropic constructs an Anthropic Messages API provider.
func NewAnthropic(cfg AnthropicConfig) (*Anthropic, error) {
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return nil, fmt.Errorf("anthropic requires a model name")
	}
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = defaultAnthropicEndpoint
	}
	return &Anthropic{
		base: baseClient{
			name:      firstNonEmpty(cfg.Name, "anthropic"),
			kind:      "anthropic",
			model:     model,
			endpoint:  endpoint,
			apiKey:    strings.TrimSpace(cfg.APIKey),
			localOnly: false,
			client:    defaultClient(cfg.HTTPClient),
			observer:  cfg.Observer,
		},
	}, nil
}

func (a *Anthropic) Name() string    { return a.base.name }
func (a *Anthropic) Model() string   { return a.base.model }
func (a *Anthropic) LocalOnly() bool { return false }

// HealthCheck verifies an API key is configured.
func (a *Anthropic) HealthCheck(_ context.Context) error {
	if a.base.apiKey == "" {
		return fmt.Errorf("anthropic API key is empty")
	}
	return nil
}

// Chat sends a request to Anthropic's /v1/messages endpoint, lifting system
// messages to the top-level field and emitting a meter.CallEvent.
func (a *Anthropic) Chat(ctx context.Context, req ChatRequest) (resp ChatResponse, err error) {
	callID := meter.NewCallID()
	started := time.Now().UTC()
	defer func() {
		resp.CallID = callID
		resp.Duration = time.Since(started)
		a.base.emit(ctx, callID, started, resp, err)
	}()

	var sysParts []string
	var msgs []map[string]any
	for _, m := range req.Messages {
		if m.Role == RoleSystem {
			sysParts = append(sysParts, m.Content)
			continue
		}
		if m.Role == RoleTool {
			msgs = append(msgs, map[string]any{
				"role": "user",
				"content": []map[string]any{{
					"type":        "tool_result",
					"tool_use_id": m.ToolCallID,
					"content":     m.Content,
				}},
			})
			continue
		}
		if len(m.ToolCalls) > 0 {
			var blocks []map[string]any
			if m.Content != "" {
				blocks = append(blocks, map[string]any{"type": "text", "text": m.Content})
			}
			for _, tc := range m.ToolCalls {
				blocks = append(blocks, map[string]any{"type": "tool_use", "id": tc.ID, "name": tc.Name, "input": tc.Arguments})
			}
			msgs = append(msgs, map[string]any{"role": "assistant", "content": blocks})
			continue
		}
		msgs = append(msgs, map[string]any{"role": string(m.Role), "content": m.Content})
	}

	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = 4096
	}
	payload := map[string]any{
		"model":      a.base.model,
		"max_tokens": maxTok,
		"messages":   msgs,
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.JSONMode && len(req.JSONSchema) == 0 {
		sysParts = append(sysParts, "Respond ONLY with a valid JSON value and no surrounding prose or markdown code fences.")
	}
	if len(sysParts) > 0 {
		payload["system"] = strings.Join(sysParts, "\n\n")
	}
	var tools []map[string]any
	for _, td := range req.Tools {
		tools = append(tools, map[string]any{
			"name":         td.Name,
			"description":  td.Description,
			"input_schema": td.Parameters,
		})
	}
	if len(req.JSONSchema) > 0 {
		// Anthropic enforces JSON Schema conformance via tool input schemas; bind a
		// synthetic output tool and force tool_choice when no interactive tools are active.
		tools = append(tools, map[string]any{
			"name":         anthropicStructuredTool,
			"description":  "Emit the final structured response matching the required JSON schema.",
			"input_schema": req.JSONSchema,
		})
		if len(req.Tools) == 0 {
			payload["tool_choice"] = map[string]any{
				"type": "tool",
				"name": anthropicStructuredTool,
			}
		}
	}
	if len(tools) > 0 {
		payload["tools"] = tools
	}

	var parsed struct {
		Model   string `json:"model"`
		Content []struct {
			Type  string         `json:"type"`
			ID    string         `json:"id"`
			Name  string         `json:"name"`
			Text  string         `json:"text"`
			Input map[string]any `json:"input"`
		} `json:"content"`
		Usage struct {
			InputTokens          int `json:"input_tokens"`
			OutputTokens         int `json:"output_tokens"`
			CacheReadInputTokens int `json:"cache_read_input_tokens"`
		} `json:"usage"`
	}
	headers := map[string]string{
		"x-api-key":         a.base.apiKey,
		"anthropic-version": "2023-06-01",
	}
	if err := a.base.postJSON(ctx, a.base.endpoint+"/v1/messages", headers, payload, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("anthropic: %w", err)
	}

	var text strings.Builder
	var structuredJSON string
	out := ChatResponse{
		Model: firstNonEmpty(parsed.Model, a.base.model),
		Usage: meter.Usage{
			InputTokens:       parsed.Usage.InputTokens,
			OutputTokens:      parsed.Usage.OutputTokens,
			CachedInputTokens: parsed.Usage.CacheReadInputTokens,
		}.Normalize(),
	}
	for _, blk := range parsed.Content {
		switch blk.Type {
		case "text":
			text.WriteString(blk.Text)
		case "tool_use":
			if len(req.JSONSchema) > 0 && blk.Name == anthropicStructuredTool {
				// Store structured tool input separately so trailing text blocks
				// returned by Anthropic cannot concatenate onto and corrupt the JSON.
				if rawJSON, marshalErr := json.Marshal(blk.Input); marshalErr == nil {
					structuredJSON = string(rawJSON)
				}
				continue
			}
			out.ToolCalls = append(out.ToolCalls, ToolCall{ID: blk.ID, Name: blk.Name, Arguments: blk.Input})
		}
	}
	if structuredJSON != "" {
		out.Content = structuredJSON
	} else {
		out.Content = text.String()
	}
	return out, nil
}
