// Package chat provides portable, metered multi-turn chat and tool-calling
// adapters for Ollama, Anthropic, Google Gemini, and OpenAI-compatible HTTP APIs.
package chat

import (
	"context"
	"time"

	"softwares.drimotta.dev/llm-connector/meter"
)

// Role identifies the speaker of a chat message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ToolDef declares a function tool that a model may invoke during a chat turn.
type ToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// ToolCall represents a single tool invocation requested by an assistant turn.
type ToolCall struct {
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments,omitempty"`
}

// Message represents a single turn in a multi-turn conversation.
type Message struct {
	Role       Role       `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolName   string     `json:"tool_name,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
}

// ChatRequest carries conversation messages, tools, and decoding constraints.
type ChatRequest struct {
	Messages    []Message
	Tools       []ToolDef
	JSONMode    bool
	JSONSchema  map[string]any
	Temperature *float64
	MaxTokens   int
	Seed        *int
}

// PromptRequest is a convenience single-turn request converted to ChatRequest
// by Complete.
type PromptRequest struct {
	SystemPrompt string
	UserPrompt   string
	JSONMode     bool
	JSONSchema   map[string]any
	MaxTokens    int
	Temperature  float64
	Seed         *int
}

// ChatResponse returns assistant output, requested tool calls, token usage, and
// the UUID v7 CallID correlating to the emitted meter.CallEvent.
type ChatResponse struct {
	CallID       string
	Content      string
	ToolCalls    []ToolCall
	Model        string
	Usage        meter.Usage
	Duration     time.Duration
}

// Provider is the common contract implemented by all chat HTTP backends.
type Provider interface {
	Name() string
	Model() string
	LocalOnly() bool
	Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
	HealthCheck(ctx context.Context) error
}

// Complete executes a single system+user prompt against any Provider.
func Complete(ctx context.Context, p Provider, req PromptRequest) (ChatResponse, error) {
	msgs := make([]Message, 0, 2)
	if req.SystemPrompt != "" {
		msgs = append(msgs, Message{Role: RoleSystem, Content: req.SystemPrompt})
	}
	msgs = append(msgs, Message{Role: RoleUser, Content: req.UserPrompt})
	temp := req.Temperature
	return p.Chat(ctx, ChatRequest{
		Messages:    msgs,
		JSONMode:    req.JSONMode,
		JSONSchema:  req.JSONSchema,
		Temperature: &temp,
		MaxTokens:   req.MaxTokens,
		Seed:        req.Seed,
	})
}
