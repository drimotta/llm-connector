// Package policy enforces fail-closed local-only endpoint verification and
// remote provider opt-in checks across llm-connector adapters.
package policy

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"strings"
)

// ErrRemoteBlocked is returned when a non-local provider or CLI runner is
// requested without explicit remote opt-in from the caller.
var ErrRemoteBlocked = errors.New("remote provider blocked by local-only policy")

// IsLoopbackEndpoint reports whether rawURL resolves strictly to a loopback host
// (localhost, 127.0.0.0/8, or ::1).
func IsLoopbackEndpoint(rawURL string) bool {
	u, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil || u.Host == "" {
		return false
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// ValidateLocalEndpoint returns an error when localOnly is true and rawURL
// points to a non-loopback host, preventing accidental off-machine transmission
// of private code or prompts.
func ValidateLocalEndpoint(name, rawURL string, localOnly bool) error {
	if !localOnly {
		return nil
	}
	if !IsLoopbackEndpoint(rawURL) {
		return fmt.Errorf("provider %q is marked local_only but endpoint %q is not a loopback address", name, rawURL)
	}
	return nil
}

// EnforcePrivacy rejects any non-local profile unless allowRemote is true.
// Returning a wrapped ErrRemoteBlocked lets callers distinguish policy denials
// from configuration or transport errors.
func EnforcePrivacy(name, kind string, localOnly, allowRemote bool) error {
	if localOnly || allowRemote {
		return nil
	}
	return fmt.Errorf("%w: provider %q (kind=%s) is not local_only; opt in explicitly to allow remote calls", ErrRemoteBlocked, name, kind)
}
