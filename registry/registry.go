// Package registry constructs privacy-checked, env-resolved, and metered
// chat.Provider, embed.Embedder, and agent.Runner instances from a
// config.ProvidersFile.
package registry

import (
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"softwares.drimotta.dev/llm-connector/agent"
	"softwares.drimotta.dev/llm-connector/chat"
	"softwares.drimotta.dev/llm-connector/config"
	"softwares.drimotta.dev/llm-connector/embed"
	"softwares.drimotta.dev/llm-connector/meter"
	"softwares.drimotta.dev/llm-connector/policy"
)

const (
	defaultChatTimeout  = 5 * time.Minute
	defaultEmbedTimeout = 60 * time.Second
	defaultAgentTimeout = 5 * time.Minute
)

// Options customizes client construction across BuildChat, BuildEmbedder, and
// BuildAgent.
type Options struct {
	AllowRemote  bool
	EnvLookup    config.EnvLookup
	HTTPClient   *http.Client
	Observer     meter.Observer
	AgentOptions []agent.Option
}

func resolveProfile(cfg config.ProvidersFile, name string, opts Options) (string, config.ProviderProfile, string, error) {
	resolvedName := strings.TrimSpace(name)
	if resolvedName == "" {
		resolvedName = cfg.DefaultName()
	}
	prof, ok := cfg.Providers[resolvedName]
	if !ok {
		return "", config.ProviderProfile{}, "", fmt.Errorf("provider profile %q not found", resolvedName)
	}
	kind := prof.CanonicalKind()
	if err := policy.EnforcePrivacy(resolvedName, kind, prof.IsLocalOnly(), opts.AllowRemote); err != nil {
		return "", config.ProviderProfile{}, "", err
	}
	return resolvedName, prof, kind, nil
}

func resolveAPIKey(name string, prof config.ProviderProfile, lookup config.EnvLookup) (string, error) {
	envName := strings.TrimSpace(prof.APIKeyEnv)
	if envName == "" {
		return "", nil
	}
	if lookup == nil {
		lookup = os.LookupEnv
	}
	val, ok := lookup(envName)
	if !ok || strings.TrimSpace(val) == "" {
		return "", fmt.Errorf("provider %q (%s) requires environment variable %s to be set", name, prof.CanonicalKind(), envName)
	}
	return strings.TrimSpace(val), nil
}

func resolveHTTPClient(prof config.ProviderProfile, fallbackTimeout time.Duration, injected *http.Client) *http.Client {
	if injected != nil {
		return injected
	}
	return &http.Client{Timeout: prof.ParsedTimeout(fallbackTimeout)}
}

// BuildChat constructs a metered chat.Provider for the named profile in cfg.
// If name is empty, cfg.DefaultName() is used.
func BuildChat(cfg config.ProvidersFile, name string, opts Options) (chat.Provider, error) {
	resolvedName, prof, kind, err := resolveProfile(cfg, name, opts)
	if err != nil {
		return nil, err
	}
	apiKey, err := resolveAPIKey(resolvedName, prof, opts.EnvLookup)
	if err != nil {
		return nil, err
	}
	hc := resolveHTTPClient(prof, defaultChatTimeout, opts.HTTPClient)

	switch kind {
	case "ollama":
		return chat.NewOllama(chat.OllamaConfig{
			Name:       resolvedName,
			Model:      prof.Model,
			Endpoint:   prof.Endpoint,
			LocalOnly:  prof.IsLocalOnly(),
			NumCtx:     prof.NumCtx,
			Seed:       prof.Seed,
			HTTPClient: hc,
			Observer:   opts.Observer,
		})
	case "anthropic":
		return chat.NewAnthropic(chat.AnthropicConfig{
			Name:       resolvedName,
			Model:      prof.Model,
			Endpoint:   prof.Endpoint,
			APIKey:     apiKey,
			HTTPClient: hc,
			Observer:   opts.Observer,
		})
	case "gemini":
		return chat.NewGemini(chat.GeminiConfig{
			Name:       resolvedName,
			Model:      prof.Model,
			Endpoint:   prof.Endpoint,
			APIKey:     apiKey,
			HTTPClient: hc,
			Observer:   opts.Observer,
		})
	case "openai-compat":
		return chat.NewOpenAICompat(chat.OpenAICompatConfig{
			Name:       resolvedName,
			Model:      prof.Model,
			Endpoint:   prof.Endpoint,
			APIKey:     apiKey,
			LocalOnly:  prof.IsLocalOnly(),
			HTTPClient: hc,
			Observer:   opts.Observer,
		})
	default:
		return nil, fmt.Errorf("provider %q has kind %q which does not support chat", resolvedName, kind)
	}
}

// BuildEmbedder constructs a metered embed.Embedder for the named profile in cfg.
// If name is empty, cfg.DefaultName() is used.
func BuildEmbedder(cfg config.ProvidersFile, name string, opts Options) (embed.Embedder, error) {
	resolvedName, prof, kind, err := resolveProfile(cfg, name, opts)
	if err != nil {
		return nil, err
	}
	apiKey, err := resolveAPIKey(resolvedName, prof, opts.EnvLookup)
	if err != nil {
		return nil, err
	}
	ecfg := embed.Config{
		Name:       resolvedName,
		Model:      prof.Model,
		Endpoint:   prof.Endpoint,
		Dimensions: prof.Dimensions,
		BatchSize:  prof.EffectiveBatchSize(),
		APIKey:     apiKey,
		LocalOnly:  prof.IsLocalOnly(),
		HTTPClient: resolveHTTPClient(prof, defaultEmbedTimeout, opts.HTTPClient),
		Observer:   opts.Observer,
	}

	switch kind {
	case "ollama":
		return embed.NewOllama(ecfg)
	case "gemini":
		return embed.NewGemini(ecfg)
	case "openai-compat":
		return embed.NewOpenAICompat(ecfg)
	default:
		return nil, fmt.Errorf("provider %q has kind %q which does not support embeddings", resolvedName, kind)
	}
}

// BuildAgent constructs a metered *agent.Runner for the named profile in cfg.
// If name is empty, cfg.DefaultName() is used.
func BuildAgent(cfg config.ProvidersFile, name string, opts Options) (*agent.Runner, error) {
	resolvedName, prof, kind, err := resolveProfile(cfg, name, opts)
	if err != nil {
		return nil, err
	}
	pcfg := agent.PresetConfig{
		Name:        resolvedName,
		Binary:      prof.Command,
		Args:        prof.Args,
		PlanModeArg: prof.PlanModeArg,
		EditModeArg: prof.EditModeArg,
		PlanArgs:    prof.PlanArgs,
		EditArgs:    prof.EditArgs,
		Model:       prof.Model,
		Effort:      prof.Effort,
		LocalOnly:   prof.IsLocalOnly(),
		Timeout:     prof.ParsedTimeout(defaultAgentTimeout),
		Env:         prof.Env,
		Observer:    opts.Observer,
	}

	switch kind {
	case "agy":
		return agent.NewAgy(pcfg, opts.AgentOptions...)
	case "claude-code":
		return agent.NewClaudeCode(pcfg, opts.AgentOptions...)
	case "codex":
		return agent.NewCodex(pcfg, opts.AgentOptions...)
	case "opencode":
		return agent.NewOpenCode(pcfg, opts.AgentOptions...)
	case "extcli":
		stdinMode := true
		if prof.StdinMode != nil {
			stdinMode = *prof.StdinMode
		}
		return agent.NewGeneric(agent.GenericConfig{
			Name:         resolvedName,
			Kind:         "extcli",
			Binary:       prof.Command,
			ArgsTemplate: prof.Args,
			PlanModeArg:  prof.PlanModeArg,
			EditModeArg:  prof.EditModeArg,
			PlanArgs:     prof.PlanArgs,
			EditArgs:     prof.EditArgs,
			Model:        prof.Model,
			Effort:       prof.Effort,
			OutputParser: prof.OutputParser,
			StdinMode:    stdinMode,
			LocalOnly:    prof.IsLocalOnly(),
			Timeout:      prof.ParsedTimeout(defaultAgentTimeout),
			Env:          prof.Env,
			Observer:     opts.Observer,
		}, opts.AgentOptions...)
	default:
		return nil, fmt.Errorf("provider %q has kind %q which does not support coding agents", resolvedName, kind)
	}
}
