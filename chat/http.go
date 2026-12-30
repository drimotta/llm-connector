package chat

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

const (
	defaultHTTPTimeout = 5 * time.Minute
	maxResponseBytes   = 8 << 20
)

type baseClient struct {
	name      string
	kind      string
	model     string
	endpoint  string
	apiKey    string
	localOnly bool
	client    *http.Client
	observer  meter.Observer
}

func (b baseClient) emit(ctx context.Context, callID string, started time.Time, resp ChatResponse, err error) {
	if b.observer == nil {
		return
	}
	model := resp.Model
	if model == "" {
		model = b.model
	}
	meter.Emit(ctx, b.observer, meter.CallEvent{
		ID:        callID,
		Operation: meter.OpChat,
		Provider:  b.name,
		Kind:      b.kind,
		Model:     model,
		LocalOnly: b.localOnly,
		StartedAt: started,
		Duration:  time.Since(started),
		Usage:     resp.Usage,
		ToolCalls: len(resp.ToolCalls),
		Error:     meter.SanitizeError(err, b.apiKey),
	})
}

func (b baseClient) postJSON(ctx context.Context, targetURL string, headers map[string]string, payload any, dst any) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, targetURL, bytes.NewReader(raw))
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return fmt.Errorf("%s", meter.SanitizeError(err, b.apiKey))
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return fmt.Errorf("read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := meter.SanitizeError(fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body))), b.apiKey)
		return fmt.Errorf("%s", msg)
	}
	if dst == nil {
		return nil
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return fmt.Errorf("decode response: %w", err)
	}
	return nil
}

func (b baseClient) getOK(ctx context.Context, targetURL string, headers map[string]string) error {
	return b.getJSON(ctx, targetURL, headers, nil)
}

func (b baseClient) getJSON(ctx context.Context, targetURL string, headers map[string]string, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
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

func defaultClient(hc *http.Client) *http.Client {
	if hc != nil {
		return hc
	}
	return &http.Client{Timeout: defaultHTTPTimeout}
}

func firstNonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}
