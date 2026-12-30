package chat

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
	"softwares.drimotta.dev/llm-connector/policy"
)

const defaultOllamaEndpoint = "http://127.0.0.1:11434"

// OllamaConfig configures an Ollama /api/chat provider adapter.
type OllamaConfig struct {
	Name       string
	Model      string
	Endpoint   string
	LocalOnly  bool
	NumCtx     int
	Seed       *int
	HTTPClient *http.Client
	Observer   meter.Observer
}

// Ollama implements Provider against a local (or explicitly opted-in remote)
// Ollama server.
type Ollama struct {
	base   baseClient
	numCtx int
	seed   *int
}

// NewOllama validates endpoint privacy policy and constructs an Ollama provider.
func NewOllama(cfg OllamaConfig) (*Ollama, error) {
	name := firstNonEmpty(cfg.Name, "ollama")
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return nil, fmt.Errorf("ollama provider %q requires a model name", name)
	}
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = defaultOllamaEndpoint
	}
	if err := policy.ValidateLocalEndpoint(name, endpoint, cfg.LocalOnly); err != nil {
		return nil, err
	}
	return &Ollama{
		base: baseClient{
			name:      name,
			kind:      "ollama",
			model:     model,
			endpoint:  endpoint,
			localOnly: cfg.LocalOnly,
			client:    defaultClient(cfg.HTTPClient),
			observer:  cfg.Observer,
		},
		numCtx: cfg.NumCtx,
		seed:   cfg.Seed,
	}, nil
}

func (o *Ollama) Name() string    { return o.base.name }
func (o *Ollama) Model() string   { return o.base.model }
func (o *Ollama) LocalOnly() bool { return o.base.localOnly }

// HealthCheck verifies the Ollama server responds on /api/tags and has the
// configured model pulled locally.
func (o *Ollama) HealthCheck(ctx context.Context) error {
	var tags struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := o.base.getJSON(ctx, o.base.endpoint+"/api/tags", nil, &tags); err != nil {
		return err
	}
	// Ollama responds HTTP 200 on /api/tags even when the configured model has not
	// been pulled yet; verify presence here so doctor checks never report false OKs
	// that immediately HTTP 404 on /api/chat.
	for _, m := range tags.Models {
		if ollamaModelMatches(o.base.model, m.Name) {
			return nil
		}
	}
	return fmt.Errorf("ollama model %q not found in /api/tags (run `ollama pull %s`)", o.base.model, o.base.model)
}

func ollamaModelMatches(configured, candidate string) bool {
	want := strings.TrimSpace(configured)
	got := strings.TrimSpace(candidate)
	if strings.EqualFold(want, got) {
		return true
	}
	if !strings.Contains(want, ":") && strings.EqualFold(want+":latest", got) {
		return true
	}
	return false
}

// Chat sends a non-streaming /api/chat request to Ollama, emitting a
// meter.CallEvent on both success and failure.
func (o *Ollama) Chat(ctx context.Context, req ChatRequest) (resp ChatResponse, err error) {
	callID := meter.NewCallID()
	started := time.Now().UTC()
	defer func() {
		resp.CallID = callID
		resp.Duration = time.Since(started)
		o.base.emit(ctx, callID, started, resp, err)
	}()

	msgs := make([]map[string]any, 0, len(req.Messages))
	callNames := make(map[string]string)
	for _, m := range req.Messages {
		om := map[string]any{"role": string(m.Role), "content": m.Content}
		if len(m.ToolCalls) > 0 {
			tcs := make([]map[string]any, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				if tc.ID != "" && tc.Name != "" {
					callNames[tc.ID] = tc.Name
				}
				tcs = append(tcs, map[string]any{
					"function": map[string]any{"name": tc.Name, "arguments": tc.Arguments},
				})
			}
			om["tool_calls"] = tcs
		}
		if m.Role == RoleTool {
			// Ollama correlates tool results by tool_name rather than tool_call_id;
			// resolve from prior assistant ToolCalls when callers only populated ToolCallID.
			if toolName := firstNonEmpty(m.ToolName, callNames[m.ToolCallID]); toolName != "" {
				om["tool_name"] = toolName
			}
		}
		msgs = append(msgs, om)
	}

	payload := map[string]any{
		"model":    o.base.model,
		"messages": msgs,
		"stream":   false,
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
	if len(req.JSONSchema) > 0 {
		payload["format"] = req.JSONSchema
	} else if req.JSONMode {
		payload["format"] = "json"
	}

	opts := map[string]any{}
	if o.numCtx > 0 {
		opts["num_ctx"] = o.numCtx
	}
	if req.Temperature != nil {
		opts["temperature"] = *req.Temperature
	}
	if req.MaxTokens > 0 {
		opts["num_predict"] = req.MaxTokens
	}
	if req.Seed != nil {
		opts["seed"] = *req.Seed
	} else if o.seed != nil {
		opts["seed"] = *o.seed
	}
	if len(opts) > 0 {
		payload["options"] = opts
	}

	var parsed struct {
		Model   string `json:"model"`
		Message struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Function struct {
					Name      string         `json:"name"`
					Arguments map[string]any `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
		PromptEvalCount int    `json:"prompt_eval_count"`
		EvalCount       int    `json:"eval_count"`
		Error           string `json:"error,omitempty"`
	}
	if err := o.base.postJSON(ctx, o.base.endpoint+"/api/chat", nil, payload, &parsed); err != nil {
		return ChatResponse{}, fmt.Errorf("ollama: %w", err)
	}
	if parsed.Error != "" {
		return ChatResponse{}, fmt.Errorf("ollama error: %s", parsed.Error)
	}

	out := ChatResponse{
		Content: parsed.Message.Content,
		Model:   firstNonEmpty(parsed.Model, o.base.model),
		Usage: meter.Usage{
			InputTokens:  parsed.PromptEvalCount,
			OutputTokens: parsed.EvalCount,
		}.Normalize(),
	}
	for _, tc := range parsed.Message.ToolCalls {
		// Assign UUID v7 call IDs because Ollama's /api/chat response omits per-call
		// identifiers and positional IDs ("call-1") collide across multi-turn loops.
		out.ToolCalls = append(out.ToolCalls, ToolCall{
			ID:        meter.NewCallID(),
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}
	return out, nil
}
