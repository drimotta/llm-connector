package meter_test

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"

	"softwares.drimotta.dev/llm-connector/meter"
)

func TestNewCallIDIsUUIDv7(t *testing.T) {
	id := meter.NewCallID()
	parsed, err := uuid.Parse(id)
	if err != nil {
		t.Fatalf("invalid UUID %q: %v", id, err)
	}
	if parsed.Version() != 7 {
		t.Fatalf("expected UUID version 7, got %d", parsed.Version())
	}
}

func TestMemoryMeterConcurrentAggregation(t *testing.T) {
	m := meter.NewMemoryMeter()
	ctx := context.Background()

	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			ev := meter.CallEvent{
				ID:        meter.NewCallID(),
				Operation: meter.OpChat,
				Provider:  "anthropic",
				Kind:      "anthropic",
				Model:     "claude-sonnet-4",
				LocalOnly: false,
				StartedAt: time.Now(),
				Duration:  50 * time.Millisecond,
				Usage: meter.Usage{
					InputTokens:       100,
					OutputTokens:      25,
					CachedInputTokens: 10,
				},
			}
			if n%5 == 0 {
				ev.Error = "http 429: rate limit"
			}
			m.Record(ctx, ev)
		}(i)
	}
	wg.Wait()

	snap := m.Snapshot()
	if snap.Total.Calls != 20 {
		t.Fatalf("Calls = %d, want 20", snap.Total.Calls)
	}
	if snap.Total.Errors != 4 {
		t.Fatalf("Errors = %d, want 4", snap.Total.Errors)
	}
	if snap.Total.Usage.InputTokens != 2000 || snap.Total.Usage.OutputTokens != 500 || snap.Total.Usage.CachedInputTokens != 200 {
		t.Fatalf("unexpected total usage: %+v", snap.Total.Usage)
	}
	if snap.Total.Usage.TotalTokens != 2500 {
		t.Fatalf("TotalTokens = %d, want 2500", snap.Total.Usage.TotalTokens)
	}
	if snap.ByProvider["anthropic"].Calls != 20 {
		t.Fatalf("ByProvider[anthropic].Calls = %d, want 20", snap.ByProvider["anthropic"].Calls)
	}
	if snap.ByModel["claude-sonnet-4"].Calls != 20 {
		t.Fatalf("ByModel[claude-sonnet-4].Calls = %d, want 20", snap.ByModel["claude-sonnet-4"].Calls)
	}
}

func TestJSONLAuditWriterAppendOnly(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "audit.jsonl")

	w1, err := meter.OpenAppendJSONL(path)
	if err != nil {
		t.Fatalf("OpenAppendJSONL #1 failed: %v", err)
	}
	w1.Record(context.Background(), meter.CallEvent{
		ID:        meter.NewCallID(),
		Operation: meter.OpChat,
		Provider:  "local",
		Kind:      "ollama",
		Model:     "qwen2.5-coder:14b",
		LocalOnly: true,
		StartedAt: time.Now().UTC(),
		Duration:  120 * time.Millisecond,
		Usage:     meter.Usage{InputTokens: 10, OutputTokens: 5},
	})
	if err := w1.Close(); err != nil {
		t.Fatal(err)
	}

	// Re-open the same file to verify append-only semantics (line 1 is preserved).
	w2, err := meter.OpenAppendJSONL(path)
	if err != nil {
		t.Fatalf("OpenAppendJSONL #2 failed: %v", err)
	}
	w2.Record(context.Background(), meter.CallEvent{
		ID:        meter.NewCallID(),
		Operation: meter.OpAgent,
		Provider:  "claude-agent",
		Kind:      "claude-code",
		Model:     "sonnet",
		Mode:      "plan",
		Workdir:   "/tmp/work",
		StartedAt: time.Now().UTC(),
		Duration:  2 * time.Second,
		Usage:     meter.Usage{InputTokens: 200, OutputTokens: 50},
		Error:     "exit status 1",
	})
	if err := w2.Close(); err != nil {
		t.Fatal(err)
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("audit file perm = %o, want 0600", info.Mode().Perm())
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("got %d JSONL lines, want 2: %s", len(lines), string(raw))
	}
	var e1, e2 meter.CallEvent
	if err := json.Unmarshal([]byte(lines[0]), &e1); err != nil {
		t.Fatalf("decode line 1: %v", err)
	}
	if err := json.Unmarshal([]byte(lines[1]), &e2); err != nil {
		t.Fatalf("decode line 2: %v", err)
	}
	if e1.Operation != meter.OpChat || e1.Usage.TotalTokens != 15 {
		t.Fatalf("unexpected e1: %+v", e1)
	}
	if e2.Operation != meter.OpAgent || e2.Usage.TotalTokens != 250 || e2.Error != "exit status 1" {
		t.Fatalf("unexpected e2: %+v", e2)
	}
}

func TestMultiObserverAndSanitizeError(t *testing.T) {
	var buf bytes.Buffer
	m := meter.NewMemoryMeter()
	jw := meter.NewJSONLAuditWriter(&buf)
	obs := meter.MultiObserver(nil, m, jw)

	sanitized := meter.SanitizeError(
		errorsStub("request failed with secret sk-ant-123456"),
		"sk-ant-123456",
	)
	if strings.Contains(sanitized, "sk-ant-123456") {
		t.Fatalf("SanitizeError leaked secret: %q", sanitized)
	}

	obs.Record(context.Background(), meter.CallEvent{
		Operation: meter.OpEmbed,
		Provider:  "openai",
		Kind:      "openai-compat",
		Model:     "text-embedding-3-small",
		Usage:     meter.Usage{InputTokens: 42},
		Error:     sanitized,
	})
	if m.Snapshot().Total.Calls != 1 {
		t.Fatalf("MemoryMeter missed event")
	}
	if buf.Len() == 0 {
		t.Fatalf("JSONLAuditWriter missed event")
	}
}

type errorsStub string

func (e errorsStub) Error() string { return string(e) }
