package policy_test

import (
	"errors"
	"testing"

	"softwares.drimotta.dev/llm-connector/policy"
)

func TestIsLoopbackEndpoint(t *testing.T) {
	tests := []struct {
		url  string
		want bool
	}{
		{"http://localhost:11434", true},
		{"http://LOCALHOST:11434/api/chat", true},
		{"http://127.0.0.1:8080", true},
		{"http://127.0.0.2:8080", true},
		{"http://[::1]:11434", true},
		{"https://api.openai.com/v1", false},
		{"http://192.168.1.10:11434", false},
		{"http://10.0.0.5:11434", false},
		{"", false},
		{"not-a-url", false},
		{"://bad", false},
	}

	for _, tc := range tests {
		if got := policy.IsLoopbackEndpoint(tc.url); got != tc.want {
			t.Errorf("IsLoopbackEndpoint(%q) = %v, want %v", tc.url, got, tc.want)
		}
	}
}

func TestValidateLocalEndpoint(t *testing.T) {
	if err := policy.ValidateLocalEndpoint("ollama-local", "http://127.0.0.1:11434", true); err != nil {
		t.Fatalf("expected loopback endpoint to pass, got %v", err)
	}
	if err := policy.ValidateLocalEndpoint("ollama-remote", "https://ollama.example.com", false); err != nil {
		t.Fatalf("expected non-localOnly endpoint to pass, got %v", err)
	}
	err := policy.ValidateLocalEndpoint("ollama-local", "https://api.example.com", true)
	if err == nil {
		t.Fatal("expected non-loopback endpoint with localOnly=true to fail")
	}
}

func TestEnforcePrivacy(t *testing.T) {
	if err := policy.EnforcePrivacy("local", "ollama", true, false); err != nil {
		t.Fatalf("localOnly=true should always pass, got %v", err)
	}
	if err := policy.EnforcePrivacy("remote", "anthropic", false, true); err != nil {
		t.Fatalf("allowRemote=true should pass, got %v", err)
	}
	err := policy.EnforcePrivacy("remote", "anthropic", false, false)
	if !errors.Is(err, policy.ErrRemoteBlocked) {
		t.Fatalf("expected ErrRemoteBlocked, got %v", err)
	}
}
