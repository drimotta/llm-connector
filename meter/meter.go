// Package meter provides native auditability and token metering for every API
// and coding-agent CLI call executed through llm-connector.
//
// Each call emits an immutable CallEvent tagged with an RFC 9562 UUID v7 ID.
// Callers may attach a thread-safe MemoryMeter for live aggregation, an
// append-only JSONLAuditWriter for durable event logging, or both via
// MultiObserver.
package meter

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// Operation identifies which llm-connector surface produced a CallEvent.
type Operation string

const (
	OpChat  Operation = "chat"
	OpEmbed Operation = "embed"
	OpAgent Operation = "agent"
)

// Usage captures token accounting reported by an LLM API or coding-agent CLI.
type Usage struct {
	InputTokens       int `json:"input_tokens"`
	OutputTokens      int `json:"output_tokens"`
	CachedInputTokens int `json:"cached_input_tokens,omitempty"`
	TotalTokens       int `json:"total_tokens"`
}

// Normalize fills TotalTokens when the provider reported input/output counts
// without an explicit total.
func (u Usage) Normalize() Usage {
	if u.TotalTokens == 0 && (u.InputTokens > 0 || u.OutputTokens > 0) {
		u.TotalTokens = u.InputTokens + u.OutputTokens
	}
	return u
}

// Add sums another Usage struct into u.
func (u Usage) Add(other Usage) Usage {
	a := u.Normalize()
	b := other.Normalize()
	return Usage{
		InputTokens:       a.InputTokens + b.InputTokens,
		OutputTokens:      a.OutputTokens + b.OutputTokens,
		CachedInputTokens: a.CachedInputTokens + b.CachedInputTokens,
		TotalTokens:       a.TotalTokens + b.TotalTokens,
	}
}

// CallEvent is the immutable audit and metering record emitted for every API
// or CLI invocation, whether it succeeded or failed.
type CallEvent struct {
	ID         string        `json:"id"`
	Operation  Operation     `json:"operation"`
	Provider   string        `json:"provider"`
	Kind       string        `json:"kind"`
	Model      string        `json:"model,omitempty"`
	LocalOnly  bool          `json:"local_only"`
	StartedAt  time.Time     `json:"started_at"`
	Duration   time.Duration `json:"duration_ns"`
	Usage      Usage         `json:"usage"`
	InputItems int           `json:"input_items,omitempty"`
	ToolCalls  int           `json:"tool_calls,omitempty"`
	Mode       string        `json:"mode,omitempty"`
	Workdir    string        `json:"workdir,omitempty"`
	Error      string        `json:"error,omitempty"`
}

// NewCallID returns a time-ordered UUID v7 identifier for correlating a call
// response with its emitted CallEvent.
func NewCallID() string {
	id, err := uuid.NewV7()
	if err != nil {
		return uuid.NewString()
	}
	return id.String()
}

// Observer consumes CallEvent records as calls finish. Implementations must be
// safe for concurrent use.
type Observer interface {
	Record(ctx context.Context, ev CallEvent)
}

// ObserverFunc adapts a function to the Observer interface.
type ObserverFunc func(ctx context.Context, ev CallEvent)

// Record invokes f(ctx, ev) when f is non-nil.
func (f ObserverFunc) Record(ctx context.Context, ev CallEvent) {
	if f != nil {
		f(ctx, ev)
	}
}

// Emit safely normalizes ev and forwards it to obs if obs is non-nil.
func Emit(ctx context.Context, obs Observer, ev CallEvent) {
	if obs == nil {
		return
	}
	if ev.ID == "" {
		ev.ID = NewCallID()
	}
	ev.Usage = ev.Usage.Normalize()
	obs.Record(ctx, ev)
}

type multiObserver struct {
	observers []Observer
}

// MultiObserver fans every CallEvent out to all non-nil observers in order.
func MultiObserver(observers ...Observer) Observer {
	filtered := make([]Observer, 0, len(observers))
	for _, o := range observers {
		if o != nil {
			filtered = append(filtered, o)
		}
	}
	if len(filtered) == 0 {
		return nil
	}
	if len(filtered) == 1 {
		return filtered[0]
	}
	return multiObserver{observers: filtered}
}

func (m multiObserver) Record(ctx context.Context, ev CallEvent) {
	ev.Usage = ev.Usage.Normalize()
	for _, obs := range m.observers {
		obs.Record(ctx, ev)
	}
}

// Counters summarizes accumulated calls, errors, duration, and token usage.
type Counters struct {
	Calls    int           `json:"calls"`
	Errors   int           `json:"errors"`
	Duration time.Duration `json:"duration_ns"`
	Usage    Usage         `json:"usage"`
}

func (c Counters) add(ev CallEvent) Counters {
	c.Calls++
	if ev.Error != "" {
		c.Errors++
	}
	c.Duration += ev.Duration
	c.Usage = c.Usage.Add(ev.Usage)
	return c
}

// Snapshot is an immutable point-in-time view of MemoryMeter counters.
type Snapshot struct {
	Total      Counters            `json:"total"`
	ByProvider map[string]Counters `json:"by_provider"`
	ByModel    map[string]Counters `json:"by_model"`
}

// MemoryMeter aggregates CallEvent metrics in memory safely across goroutines.
type MemoryMeter struct {
	mu         sync.RWMutex
	total      Counters
	byProvider map[string]Counters
	byModel    map[string]Counters
}

// NewMemoryMeter returns an initialized MemoryMeter ready for concurrent use.
func NewMemoryMeter() *MemoryMeter {
	return &MemoryMeter{
		byProvider: make(map[string]Counters),
		byModel:    make(map[string]Counters),
	}
}

// Record adds ev to global, per-provider, and per-model counters.
func (m *MemoryMeter) Record(_ context.Context, ev CallEvent) {
	ev.Usage = ev.Usage.Normalize()
	m.mu.Lock()
	defer m.mu.Unlock()
	m.total = m.total.add(ev)
	if ev.Provider != "" {
		m.byProvider[ev.Provider] = m.byProvider[ev.Provider].add(ev)
	}
	if ev.Model != "" {
		m.byModel[ev.Model] = m.byModel[ev.Model].add(ev)
	}
}

// Snapshot returns a copy of the accumulated counters.
func (m *MemoryMeter) Snapshot() Snapshot {
	m.mu.RLock()
	defer m.mu.RUnlock()
	byProv := make(map[string]Counters, len(m.byProvider))
	for k, v := range m.byProvider {
		byProv[k] = v
	}
	byModel := make(map[string]Counters, len(m.byModel))
	for k, v := range m.byModel {
		byModel[k] = v
	}
	return Snapshot{
		Total:      m.total,
		ByProvider: byProv,
		ByModel:    byModel,
	}
}

// JSONLAuditWriter is a thread-safe, append-only event logger that writes one
// JSON-encoded CallEvent per line to an underlying io.Writer.
type JSONLAuditWriter struct {
	mu     sync.Mutex
	w      io.Writer
	closer io.Closer
	enc    *json.Encoder
}

// NewJSONLAuditWriter wraps w as an append-only JSONL CallEvent observer.
func NewJSONLAuditWriter(w io.Writer) *JSONLAuditWriter {
	return &JSONLAuditWriter{
		w:   w,
		enc: json.NewEncoder(w),
	}
}

// OpenAppendJSONL opens path in append-only mode (O_CREATE|O_WRONLY|O_APPEND,
// 0o600 permissions) so prior audit records are never truncated or overwritten.
func OpenAppendJSONL(path string) (*JSONLAuditWriter, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open audit log %q: %w", path, err)
	}
	return &JSONLAuditWriter{
		w:      f,
		closer: f,
		enc:    json.NewEncoder(f),
	}, nil
}

// Record appends ev as a single JSON line.
func (w *JSONLAuditWriter) Record(_ context.Context, ev CallEvent) {
	ev.Usage = ev.Usage.Normalize()
	if ev.ID == "" {
		ev.ID = NewCallID()
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	_ = w.enc.Encode(ev)
}

// Close closes the underlying file handle if opened via OpenAppendJSONL.
func (w *JSONLAuditWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closer == nil {
		return nil
	}
	return w.closer.Close()
}

// SanitizeError converts err to text and redacts any non-empty secret strings
// so credentials never leak into returned errors or append-only audit logs.
func SanitizeError(err error, secrets ...string) string {
	if err == nil {
		return ""
	}
	msg := err.Error()
	for _, s := range secrets {
		s = strings.TrimSpace(s)
		if s != "" {
			msg = strings.ReplaceAll(msg, s, "[REDACTED]")
		}
	}
	return msg
}
