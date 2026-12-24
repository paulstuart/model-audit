package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Model is the subset of a Lemonade /api/v1/models entry that the audit uses.
type Model struct {
	ID               string   `json:"id"`
	Checkpoint       string   `json:"checkpoint"` // "owner/repo:variant", variant optional
	Recipe           string   `json:"recipe"`     // inference engine
	Labels           []string `json:"labels"`
	Components       []string `json:"components"` // members, for collections
	SizeGB           float64  `json:"size"`       // 0 when the server doesn't know
	MaxContextWindow int      `json:"max_context_window"`
	Downloaded       bool     `json:"downloaded"`
}

type client struct {
	base   string
	apiKey string
	http   *http.Client
}

func (c *client) do(ctx context.Context, method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.base, "/")+path, body)
	if err != nil {
		return err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("%s %s: %s: %s", method, path, resp.Status, bytes.TrimSpace(b))
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return fmt.Errorf("%s %s: decoding response: %w", method, path, err)
	}
	return nil
}

func (c *client) models(ctx context.Context) ([]Model, error) {
	var r struct {
		Data []Model `json:"data"`
	}
	if err := c.do(ctx, http.MethodGet, "/api/v1/models", nil, &r); err != nil {
		return nil, err
	}
	if len(r.Data) == 0 {
		return nil, errors.New("server returned no models")
	}
	return r.Data, nil
}

// loaded returns the IDs of the loaded models. This comes from /health because
// /models ignores a status=loaded filter and returns everything.
func (c *client) loaded(ctx context.Context) (map[string]bool, error) {
	var r struct {
		Loaded *[]struct {
			Name string `json:"model_name"`
		} `json:"all_models_loaded"`
	}
	if err := c.do(ctx, http.MethodGet, "/api/v1/health", nil, &r); err != nil {
		return nil, err
	}
	if r.Loaded == nil {
		return nil, errors.New("health response has no all_models_loaded; cannot tell which models are in use")
	}
	out := map[string]bool{}
	for _, m := range *r.Loaded {
		out[m.Name] = true
	}
	return out, nil
}

func (c *client) chat(ctx context.Context, model, prompt string) (string, error) {
	in := map[string]any{
		"model":            model,
		"temperature":      0,
		"max_tokens":       8000,
		"reasoning_effort": "low",
		"messages":         []map[string]string{{"role": "user", "content": prompt}},
	}
	var r struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := c.do(ctx, http.MethodPost, "/api/v1/chat/completions", in, &r); err != nil {
		return "", err
	}
	if len(r.Choices) == 0 {
		return "", errors.New("chat response has no choices")
	}
	ch := r.Choices[0]
	if ch.FinishReason == "length" || strings.TrimSpace(ch.Message.Content) == "" {
		return "", fmt.Errorf("no complete answer from %s (finish_reason %q)", model, ch.FinishReason)
	}
	return ch.Message.Content, nil
}
