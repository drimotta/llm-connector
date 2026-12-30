// Package embed provides batched, metered embedding adapters for Ollama,
// Google Gemini, and OpenAI-compatible HTTP endpoints.
package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
	"softwares.drimotta.dev/llm-connector/policy"
)

const (
	maxEmbedInputChars = 6000
	defaultBatchSize   = 32
	defaultHTTPTimeout = 60 * time.Second
	maxResponseBytes   = 16 << 20
)

// Embedder converts batches of text into fixed-dimension dense float32 vectors.
type Embedder interface {
	Name() string
	ModelID() string
	Dimensions() int
	LocalOnly() bool
	Embed(ctx context.Context, texts []string) ([][]float32, error)
	HealthCheck(ctx context.Context) error
}

// Config configures an embedding adapter.
type Config struct {
	Name       string
	Model      string
	Endpoint   string
	Dimensions int
	BatchSize  int
	APIKey     string
	LocalOnly  bool
	HTTPClient *http.Client
	Observer   meter.Observer
}

type baseEmbedder struct {
	name       string
	kind       string
	modelID    string
	model      string
	endpoint   string
	dimensions int
	batchSize  int
	apiKey     string
	localOnly  bool
	client     *http.Client
	observer   meter.Observer
}

func newBase(kind, defaultName, defaultEndpoint string, cfg Config) (baseEmbedder, error) {
	name := strings.TrimSpace(cfg.Name)
	if name == "" {
		name = defaultName
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return baseEmbedder{}, fmt.Errorf("%s embedder %q requires a model name", kind, name)
	}
	if cfg.Dimensions <= 0 {
		return baseEmbedder{}, fmt.Errorf("%s embedder %q requires positive dimensions, got %d", kind, name, cfg.Dimensions)
	}
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = defaultEndpoint
	}
	batchSize := cfg.BatchSize
	if batchSize <= 0 {
		batchSize = defaultBatchSize
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: defaultHTTPTimeout}
	}
	return baseEmbedder{
		name:       name,
		kind:       kind,
		modelID:    fmt.Sprintf("%s:%s:%d", kind, model, cfg.Dimensions),
		model:      model,
		endpoint:   endpoint,
		dimensions: cfg.Dimensions,
		batchSize:  batchSize,
		apiKey:     strings.TrimSpace(cfg.APIKey),
		localOnly:  cfg.LocalOnly,
		client:     client,
		observer:   cfg.Observer,
	}, nil
}

func (b baseEmbedder) Name() string    { return b.name }
func (b baseEmbedder) ModelID() string { return b.modelID }
func (b baseEmbedder) Dimensions() int { return b.dimensions }
func (b baseEmbedder) LocalOnly() bool { return b.localOnly }

func (b baseEmbedder) runBatched(
	ctx context.Context,
	texts []string,
	fn func(context.Context, []string) ([][]float32, int, error),
) (out [][]float32, err error) {
	if len(texts) == 0 {
		return nil, nil
	}
	callID := meter.NewCallID()
	started := time.Now().UTC()
	totalPromptTokens := 0
	defer func() {
		meter.Emit(ctx, b.observer, meter.CallEvent{
			ID:         callID,
			Operation:  meter.OpEmbed,
			Provider:   b.name,
			Kind:       b.kind,
			Model:      b.model,
			LocalOnly:  b.localOnly,
			StartedAt:  started,
			Duration:   time.Since(started),
			Usage:      meter.Usage{InputTokens: totalPromptTokens}.Normalize(),
			InputItems: len(texts),
			Error:      meter.SanitizeError(err, b.apiKey),
		})
	}()

	out = make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += b.batchSize {
		end := start + b.batchSize
		if end > len(texts) {
			end = len(texts)
		}
		part, tokens, batchErr := fn(ctx, clampTexts(texts[start:end]))
		totalPromptTokens += tokens
		if batchErr != nil {
			return nil, batchErr
		}
		out = append(out, part...)
	}
	return out, nil
}

func (b baseEmbedder) postJSON(ctx context.Context, url string, headers map[string]string, body any, dst any) error {
	raw, err := json.Marshal(body)
	if err != nil {
		return fmt.Errorf("marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return fmt.Errorf("%s", meter.SanitizeError(err, b.apiKey))
	}
	defer func() { _ = resp.Body.Close() }()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return fmt.Errorf("read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := meter.SanitizeError(fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBody))), b.apiKey)
		return fmt.Errorf("%s", msg)
	}
	if err := json.Unmarshal(respBody, dst); err != nil {
		return fmt.Errorf("decode response: %w", err)
	}
	return nil
}

func (b baseEmbedder) getOK(ctx context.Context, url string, headers map[string]string) error {
	return b.getJSON(ctx, url, headers, nil)
}

func (b baseEmbedder) getJSON(ctx context.Context, url string, headers map[string]string, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return fmt.Errorf("build health request: %w", err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return fmt.Errorf("%s", meter.SanitizeError(err, b.apiKey))
	}
	defer func() { _ = resp.Body.Close() }()
	body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if readErr != nil {
		return fmt.Errorf("read health response: %w", readErr)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		if len(body) > 4096 {
			body = body[:4096]
		}
		msg := meter.SanitizeError(fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body))), b.apiKey)
		return fmt.Errorf("%s", msg)
	}
	if dst != nil {
		if err := json.Unmarshal(body, dst); err != nil {
			return fmt.Errorf("decode health response: %w", err)
		}
	}
	return nil
}

func clampTexts(in []string) []string {
	out := make([]string, len(in))
	for i, t := range in {
		if len(t) > maxEmbedInputChars {
			out[i] = t[:maxEmbedInputChars]
		} else {
			out[i] = t
		}
	}
	return out
}

// Ollama calls Ollama's /api/embed endpoint.
type Ollama struct{ baseEmbedder }

// NewOllama validates endpoint privacy policy and constructs an Ollama Embedder.
func NewOllama(cfg Config) (*Ollama, error) {
	base, err := newBase("ollama", "ollama", "http://127.0.0.1:11434", cfg)
	if err != nil {
		return nil, err
	}
	if err := policy.ValidateLocalEndpoint(base.name, base.endpoint, base.localOnly); err != nil {
		return nil, err
	}
	return &Ollama{baseEmbedder: base}, nil
}

// HealthCheck verifies Ollama responds on /api/tags and has the configured
// embedding model pulled locally.
func (o *Ollama) HealthCheck(ctx context.Context) error {
	var tags struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := o.getJSON(ctx, o.endpoint+"/api/tags", nil, &tags); err != nil {
		return err
	}
	want := strings.TrimSpace(o.model)
	for _, m := range tags.Models {
		got := strings.TrimSpace(m.Name)
		if strings.EqualFold(want, got) || (!strings.Contains(want, ":") && strings.EqualFold(want+":latest", got)) {
			return nil
		}
	}
	return fmt.Errorf("ollama embed model %q not found in /api/tags (run `ollama pull %s`)", o.model, o.model)
}

// Embed requests dense vectors in batches from Ollama's /api/embed endpoint.
func (o *Ollama) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return o.runBatched(ctx, texts, func(ctx context.Context, batch []string) ([][]float32, int, error) {
		payload := map[string]any{"model": o.model, "input": batch}
		var resp struct {
			Embeddings      [][]float32 `json:"embeddings"`
			PromptEvalCount int         `json:"prompt_eval_count"`
		}
		if err := o.postJSON(ctx, o.endpoint+"/api/embed", nil, payload, &resp); err != nil {
			return nil, 0, fmt.Errorf("ollama embed: %w", err)
		}
		if len(resp.Embeddings) != len(batch) {
			return nil, resp.PromptEvalCount, fmt.Errorf("ollama embed: got %d embeddings for %d inputs", len(resp.Embeddings), len(batch))
		}
		return resp.Embeddings, resp.PromptEvalCount, nil
	})
}

// Gemini calls Google's batchEmbedContents endpoint using x-goog-api-key header auth.
type Gemini struct{ baseEmbedder }

// NewGemini constructs a Gemini Embedder.
func NewGemini(cfg Config) (*Gemini, error) {
	base, err := newBase("gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta", cfg)
	if err != nil {
		return nil, err
	}
	if !strings.HasSuffix(base.endpoint, "/v1beta") && !strings.HasSuffix(base.endpoint, "/v1") {
		base.endpoint += "/v1beta"
	}
	base.localOnly = false
	return &Gemini{baseEmbedder: base}, nil
}

func (g *Gemini) headers() map[string]string {
	if g.apiKey == "" {
		return nil
	}
	return map[string]string{"x-goog-api-key": g.apiKey}
}

func (g *Gemini) modelPath() string {
	if strings.HasPrefix(g.model, "models/") {
		return g.model
	}
	return "models/" + g.model
}

// HealthCheck verifies the Gemini embedding model responds with header auth.
func (g *Gemini) HealthCheck(ctx context.Context) error {
	if g.apiKey == "" {
		return fmt.Errorf("gemini API key is empty")
	}
	return g.getOK(ctx, g.endpoint+"/"+g.modelPath(), g.headers())
}

// Embed requests dense vectors in batches from Gemini's batchEmbedContents API.
func (g *Gemini) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return g.runBatched(ctx, texts, func(ctx context.Context, batch []string) ([][]float32, int, error) {
		mp := g.modelPath()
		requests := make([]map[string]any, len(batch))
		for i, text := range batch {
			requests[i] = map[string]any{
				"model":                mp,
				"content":              map[string]any{"parts": []map[string]string{{"text": text}}},
				"outputDimensionality": g.dimensions,
			}
		}
		var resp struct {
			Embeddings []struct {
				Values []float32 `json:"values"`
			} `json:"embeddings"`
		}
		target := fmt.Sprintf("%s/%s:batchEmbedContents", g.endpoint, mp)
		if err := g.postJSON(ctx, target, g.headers(), map[string]any{"requests": requests}, &resp); err != nil {
			return nil, 0, fmt.Errorf("gemini embed: %w", err)
		}
		if len(resp.Embeddings) != len(batch) {
			return nil, 0, fmt.Errorf("gemini embed: got %d embeddings for %d inputs", len(resp.Embeddings), len(batch))
		}
		out := make([][]float32, len(resp.Embeddings))
		for i, item := range resp.Embeddings {
			out[i] = item.Values
		}
		return out, 0, nil
	})
}

// OpenAICompat calls OpenAI or any OpenAI-compatible /v1/embeddings endpoint.
type OpenAICompat struct{ baseEmbedder }

// NewOpenAICompat constructs an OpenAI-compatible Embedder.
func NewOpenAICompat(cfg Config) (*OpenAICompat, error) {
	base, err := newBase("openai-compat", "openai-compat", "https://api.openai.com/v1", cfg)
	if err != nil {
		return nil, err
	}
	if err := policy.ValidateLocalEndpoint(base.name, base.endpoint, base.localOnly); err != nil {
		return nil, err
	}
	if !strings.HasSuffix(base.endpoint, "/v1") {
		base.endpoint += "/v1"
	}
	return &OpenAICompat{baseEmbedder: base}, nil
}

func (o *OpenAICompat) headers() map[string]string {
	if o.apiKey == "" {
		return nil
	}
	return map[string]string{"Authorization": "Bearer " + o.apiKey}
}

// HealthCheck verifies the OpenAI-compatible server responds on /v1/models.
func (o *OpenAICompat) HealthCheck(ctx context.Context) error {
	return o.getOK(ctx, o.endpoint+"/models", o.headers())
}

// Embed requests dense vectors in batches from /v1/embeddings and sorts items
// defensively by response index.
func (o *OpenAICompat) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return o.runBatched(ctx, texts, func(ctx context.Context, batch []string) ([][]float32, int, error) {
		payload := map[string]any{"model": o.model, "input": batch}
		var resp struct {
			Data []struct {
				Index     int       `json:"index"`
				Embedding []float32 `json:"embedding"`
			} `json:"data"`
			Usage struct {
				PromptTokens int `json:"prompt_tokens"`
			} `json:"usage"`
		}
		if err := o.postJSON(ctx, o.endpoint+"/embeddings", o.headers(), payload, &resp); err != nil {
			return nil, 0, fmt.Errorf("openai-compat embed: %w", err)
		}
		if len(resp.Data) != len(batch) {
			return nil, resp.Usage.PromptTokens, fmt.Errorf("openai-compat embed: got %d embeddings for %d inputs", len(resp.Data), len(batch))
		}
		// Sort defensively by response index because OpenAI-compatible servers
		// are not guaranteed to preserve input order in JSON arrays.
		sort.Slice(resp.Data, func(i, j int) bool {
			return resp.Data[i].Index < resp.Data[j].Index
		})
		out := make([][]float32, len(resp.Data))
		for i, item := range resp.Data {
			out[i] = item.Embedding
		}
		return out, resp.Usage.PromptTokens, nil
	})
}
