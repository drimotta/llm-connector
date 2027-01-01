package chat

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

const defaultGeminiEndpoint = "https://generativelanguage.googleapis.com/v1beta"

// GeminiConfig configures a Google Gemini REST API adapter authenticated via
// the x-goog-api-key HTTP header.
type GeminiConfig struct {
	Name       string
	Model      string
	Endpoint   string
	APIKey     string
	HTTPClient *http.Client
	Observer   meter.Observer
}

// Gemini implements Provider against Google Gemini's generateContent REST API.
type Gemini struct {
	base baseClient
}

// NewGemini constructs a Gemini REST API provider.
// Endpoints without a /v1beta suffix have /v1beta appended so callers may pass
// either the host root or the versioned base URL.
func NewGemini(cfg GeminiConfig) (*Gemini, error) {
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return nil, fmt.Errorf("gemini requires a model name")
	}
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = defaultGeminiEndpoint
	} else if !strings.HasSuffix(endpoint, "/v1beta") && !strings.HasSuffix(endpoint, "/v1") {
		endpoint += "/v1beta"
	}
	return &Gemini{
		base: baseClient{
			name:      firstNonEmpty(cfg.Name, "gemini"),
			kind:      "gemini",
			model:     model,
			endpoint:  endpoint,
			apiKey:    strings.TrimSpace(cfg.APIKey),
			localOnly: false,
			client:    defaultClient(cfg.HTTPClient),
			observer:  cfg.Observer,
		},
	}, nil
}

func (g *Gemini) Name() string    { return g.base.name }
func (g *Gemini) Model() string   { return g.base.model }
func (g *Gemini) LocalOnly() bool { return false }

func (g *Gemini) headers() map[string]string {
	if g.base.apiKey == "" {
		return nil
	}
	// Send the API key strictly in a request header rather than a URL query
	// parameter so credentials never appear in HTTP access logs or errors.
	return map[string]string{"x-goog-api-key": g.base.apiKey}
}

// HealthCheck verifies the configured Gemini model is reachable using header auth.
func (g *Gemini) HealthCheck(ctx context.Context) error {
	if g.base.apiKey == "" {
		return fmt.Errorf("gemini API key is empty")
	}
	target := fmt.Sprintf("%s/models/%s", g.base.endpoint, url.PathEscape(g.base.model))
	return g.base.getOK(ctx, target, g.headers())
}

// Chat sends a generateContent request to Gemini and emits a meter.CallEvent.
func (g *Gemini) Chat(ctx context.Context, req ChatRequest) (resp ChatResponse, err error) {
	callID := meter.NewCallID()
	started := time.Now().UTC()
	defer func() {
		resp.CallID = callID
		resp.Duration = time.Since(started)
		g.base.emit(ctx, callID, started, resp, err)
	}()

	var sysParts []map[string]string
	var contents []map[string]any
	for _, m := range req.Messages {
		if m.Role == RoleSystem {
			sysParts = append(sysParts, map[string]string{"text": m.Content})
			continue
		}
		role := "user"
		if m.Role == RoleAssistant {
			role = "model"
		}
		var parts []map[string]any
		if m.Role == RoleTool {
			parts = append(parts, map[string]any{
				"functionResponse": map[string]any{
					"name":     m.ToolName,
					"response": map[string]any{"output": m.Content},
				},
			})
		} else {
			if m.Content != "" {
				parts = append(parts, map[string]any{"text": m.Content})
			}
			for _, tc := range m.ToolCalls {
				parts = append(parts, map[string]any{
					"functionCall": map[string]any{"name": tc.Name, "args": tc.Arguments},
				})
			}
		}
		contents = append(contents, map[string]any{"role": role, "parts": parts})
	}

	payload := map[string]any{"contents": contents}
	if len(sysParts) > 0 {
		payload["systemInstruction"] = map[string]any{"parts": sysParts}
	}
	if len(req.Tools) > 0 {
		decls := make([]map[string]any, 0, len(req.Tools))
		for _, td := range req.Tools {
			decls = append(decls, map[string]any{
				"name":        td.Name,
				"description": td.Description,
				"parameters":  td.Parameters,
			})
		}
		payload["tools"] = []map[string]any{{"functionDeclarations": decls}}
	}

	genCfg := map[string]any{}
	if req.Temperature != nil {
		genCfg["temperature"] = *req.Temperature
	}
	if req.MaxTokens > 0 {
		genCfg["maxOutputTokens"] = req.MaxTokens
	}
	if req.JSONMode || len(req.JSONSchema) > 0 {
		genCfg["responseMimeType"] = "application/json"
	}
	if len(req.JSONSchema) > 0 {
		// Strip JSON Schema keywords unsupported by Gemini's OpenAPI-subset
		// responseSchema (such as additionalProperties and $schema) on a deep copy
		// so strict schemas shared with Ollama/Anthropic/OpenAI do not HTTP 400.
		genCfg["responseSchema"] = sanitizeGeminiSchema(req.JSONSchema)
	}
	if len(genCfg) > 0 {
		payload["generationConfig"] = genCfg
	}

	target := fmt.Sprintf("%s/models/%s:generateContent", g.base.endpoint, url.PathEscape(g.base.model))
	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text         string `json:"text"`
					FunctionCall *struct {
						Name string         `json:"name"`
						Args map[string]any `json:"args"`
					} `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
		UsageMetadata struct {
			PromptTokenCount        int `json:"promptTokenCount"`
			CandidatesTokenCount    int `json:"candidatesTokenCount"`
			CachedContentTokenCount int `json:"cachedContentTokenCount"`
		} `json:"usageMetadata"`
	}
	if err := g.base.postJSON(ctx, target, g.headers(), payload, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("gemini: %w", err)
	}

	var text strings.Builder
	out := ChatResponse{
		Model: g.base.model,
		Usage: meter.Usage{
			InputTokens:       parsed.UsageMetadata.PromptTokenCount,
			OutputTokens:      parsed.UsageMetadata.CandidatesTokenCount,
			CachedInputTokens: parsed.UsageMetadata.CachedContentTokenCount,
		}.Normalize(),
	}
	if len(parsed.Candidates) > 0 {
		for _, part := range parsed.Candidates[0].Content.Parts {
			if part.Text != "" {
				text.WriteString(part.Text)
			}
			if part.FunctionCall != nil {
				out.ToolCalls = append(out.ToolCalls, ToolCall{
					ID:        meter.NewCallID(),
					Name:      part.FunctionCall.Name,
					Arguments: part.FunctionCall.Args,
				})
			}
		}
	}
	out.Content = text.String()
	return out, nil
}

func sanitizeGeminiSchema(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		switch k {
		case "$schema", "$id", "additionalProperties", "default", "examples":
			continue
		case "properties", "$defs", "definitions":
			// Keys inside properties/$defs/definitions are user-defined field or
			// definition names (e.g., a JSON field literally named "default" or
			// "examples"); preserve every key and only sanitize each child schema.
			if propMap, ok := v.(map[string]any); ok {
				cp := make(map[string]any, len(propMap))
				for propName, propSchema := range propMap {
					cp[propName] = sanitizeGeminiSchemaValue(propSchema)
				}
				out[k] = cp
				continue
			}
		}
		out[k] = sanitizeGeminiSchemaValue(v)
	}
	return out
}

func sanitizeGeminiSchemaValue(v any) any {
	switch typed := v.(type) {
	case map[string]any:
		return sanitizeGeminiSchema(typed)
	case []any:
		cp := make([]any, len(typed))
		for i, elem := range typed {
			cp[i] = sanitizeGeminiSchemaValue(elem)
		}
		return cp
	case []map[string]any:
		cp := make([]map[string]any, len(typed))
		for i, elem := range typed {
			cp[i] = sanitizeGeminiSchema(elem)
		}
		return cp
	default:
		return v
	}
}
