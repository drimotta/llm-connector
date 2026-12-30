package embed_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"softwares.drimotta.dev/llm-connector/embed"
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

func TestOllamaEmbedBatchClampAndMeter(t *testing.T) {
	calls := 0
	var maxSeenLen int
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/api/tags" {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"models":[{"name":"nomic-embed-text:latest"}]}`))
			return
		}
		calls++
		var req struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		vecs := make([][]float32, len(req.Input))
		for i, s := range req.Input {
			if len(s) > maxSeenLen {
				maxSeenLen = len(s)
			}
			vecs[i] = []float32{float32(i), 1.0}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"embeddings":        vecs,
			"prompt_eval_count": len(req.Input) * 10,
		})
	})

	mm := meter.NewMemoryMeter()
	e, err := embed.NewOllama(embed.Config{
		Name:       "local-embed",
		Model:      "nomic-embed-text",
		Endpoint:   "http://127.0.0.1:11434",
		Dimensions: 2,
		BatchSize:  2,
		LocalOnly:  true,
		HTTPClient: hc,
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("NewOllama failed: %v", err)
	}
	if err := e.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}

	// Empty input makes zero HTTP calls.
	empty, err := e.Embed(context.Background(), nil)
	if err != nil || empty != nil || calls != 0 {
		t.Fatalf("expected nil, nil, 0 calls; got %v, %v, %d", empty, err, calls)
	}

	long := strings.Repeat("x", 7500)
	vecs, err := e.Embed(context.Background(), []string{"a", "b", "c", "d", long})
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if calls != 3 || len(vecs) != 5 {
		t.Fatalf("calls=%d len(vecs)=%d, want 3 and 5", calls, len(vecs))
	}
	if maxSeenLen > 6000 {
		t.Fatalf("expected input clamped to 6000 chars, got %d", maxSeenLen)
	}
	snap := mm.Snapshot()
	if snap.Total.Calls != 1 || snap.Total.Usage.InputTokens != 50 {
		t.Fatalf("unexpected meter snapshot: %+v", snap)
	}
}

func TestGeminiEmbedHeaderAuthAndDim(t *testing.T) {
	var gotKey, gotQuery, gotPath string
	var gotDim int
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-goog-api-key")
		gotQuery = r.URL.Query().Get("key")
		gotPath = r.URL.Path
		if r.Method == http.MethodGet {
			w.WriteHeader(http.StatusOK)
			return
		}
		var req struct {
			Requests []struct {
				OutputDimensionality int `json:"outputDimensionality"`
			} `json:"requests"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if len(req.Requests) > 0 {
			gotDim = req.Requests[0].OutputDimensionality
		}
		_, _ = w.Write([]byte(`{"embeddings":[{"values":[0.1,0.2]},{"values":[0.3,0.4]}]}`))
	})

	e, err := embed.NewGemini(embed.Config{
		Name:       "gemini-embed",
		Model:      "text-embedding-004",
		Endpoint:   "https://gemini.test",
		Dimensions: 768,
		APIKey:     "gem-emb-key",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewGemini failed: %v", err)
	}
	if err := e.HealthCheck(context.Background()); err != nil {
		t.Fatalf("HealthCheck failed: %v", err)
	}
	vecs, err := e.Embed(context.Background(), []string{"one", "two"})
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if len(vecs) != 2 || gotDim != 768 {
		t.Fatalf("vecs=%d dim=%d", len(vecs), gotDim)
	}
	if gotKey != "gem-emb-key" || gotQuery != "" {
		t.Fatalf("expected header auth only, got header=%q query=%q", gotKey, gotQuery)
	}
	if gotPath != "/v1beta/models/text-embedding-004:batchEmbedContents" {
		t.Fatalf("unexpected path: %q", gotPath)
	}
}

func TestOpenAICompatEmbedIndexSortAndCountMismatch(t *testing.T) {
	mismatch := false
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			w.WriteHeader(http.StatusOK)
			return
		}
		if mismatch {
			_, _ = w.Write([]byte(`{"data":[{"index":0,"embedding":[1]}],"usage":{"prompt_tokens":5}}`))
			return
		}
		// Out-of-order response indices to verify defensive sorting.
		_, _ = w.Write([]byte(`{
			"data": [
				{"index": 1, "embedding": [2, 2]},
				{"index": 0, "embedding": [1, 1]}
			],
			"usage": {"prompt_tokens": 17}
		}`))
	})

	mm := meter.NewMemoryMeter()
	e, err := embed.NewOpenAICompat(embed.Config{
		Name:       "openai-embed",
		Model:      "text-embedding-3-small",
		Endpoint:   "https://openai.test/v1",
		Dimensions: 2,
		APIKey:     "sk-emb",
		HTTPClient: hc,
		Observer:   mm,
	})
	if err != nil {
		t.Fatalf("NewOpenAICompat failed: %v", err)
	}
	vecs, err := e.Embed(context.Background(), []string{"first", "second"})
	if err != nil {
		t.Fatalf("Embed failed: %v", err)
	}
	if vecs[0][0] != 1 || vecs[1][0] != 2 {
		t.Fatalf("expected sorted embeddings, got %+v", vecs)
	}
	if mm.Snapshot().Total.Usage.InputTokens != 17 {
		t.Fatalf("expected 17 metered prompt tokens, got %+v", mm.Snapshot())
	}

	mismatch = true
	if _, err := e.Embed(context.Background(), []string{"a", "b"}); err == nil {
		t.Fatal("expected embedding count mismatch error")
	}
	if mm.Snapshot().Total.Errors != 1 {
		t.Fatalf("expected error count 1 in meter, got %+v", mm.Snapshot())
	}
}

func TestOllamaEmbedRejectsNonLoopbackWhenLocalOnly(t *testing.T) {
	_, err := embed.NewOllama(embed.Config{
		Model:      "nomic-embed-text",
		Endpoint:   "https://remote.example.com",
		Dimensions: 768,
		LocalOnly:  true,
	})
	if err == nil {
		t.Fatal("expected loopback validation error")
	}
}

func TestOllamaEmbedHealthCheckVerifiesConfiguredModel(t *testing.T) {
	hc := newMockClient(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"models":[{"name":"nomic-embed-text:latest"}]}`))
	})
	missing, err := embed.NewOllama(embed.Config{
		Model:      "mxbai-embed-large",
		Dimensions: 1024,
		LocalOnly:  true,
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatalf("NewOllama: %v", err)
	}
	if err := missing.HealthCheck(context.Background()); err == nil || !strings.Contains(err.Error(), "mxbai-embed-large") {
		t.Fatalf("expected missing embed model error, got %v", err)
	}
}
