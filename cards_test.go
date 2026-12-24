package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestParseCard(t *testing.T) {
	for name, front := range map[string]string{
		"scalar": "base_model: a/B",
		"quoted": `base_model: "a/B" # note`,
		"inline": "base_model: [a/B, c/D]",
		"block":  "tags:\n- x\nbase_model:\n  - a/B\n  - c/D\nlicense: mit",
		"flush":  "base_model:\n- a/B\nbase_model_relation: quantized",
	} {
		if got := parseCard("---\n" + front + "\n---\n# T").Base; got != "a/B" {
			t.Errorf("%s: base %q", name, got)
		}
	}
	if got := parseCard("---\nbase_model:\nlicense: mit\ntags:\n- x\n---\n").Base; got != "" {
		t.Errorf("empty base_model gave %q", got)
	}
	body := "---\na: b\n---\n<div>\n<a href=\"x\">Website</a> &bull; <a>Docs</a>\n</div>\n# Title\n> [!NOTE]\n> a callout that has quite a few words in it, really\n\n" +
		"![b](b.png)\nA [LoRA adapter](http://x) trained with **reinforcement learning**,\nmerged into the base.\n\nMore."
	if got, want := parseCard(body).Summary, "A LoRA adapter trained with reinforcement learning, merged into the base."; got != want {
		t.Errorf("summary %q", got)
	}
}

func TestLineage(t *testing.T) {
	cards := map[string]string{
		"/q/Foo-GGUF":       "base_model: u/Foo",
		"/u/Foo":            "base_model: org/Foo",
		"/org/Foo":          "license: mit",
		"/q/Foo-Tuned-GGUF": "base_model: t/Foo-Tuned",
		"/t/Foo-Tuned":      "base_model: org/Foo",
		"/q/Orphan-GGUF":    "base_model: gone/Orphan",
		"/q/Silent-GGUF":    "license: mit",
		"/a/Loop":           "base_model: b/Loop",
		"/b/Loop":           "base_model: a/Loop",
	}
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		c, ok := cards[strings.TrimSuffix(r.URL.Path, "/raw/main/README.md")]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write([]byte("---\n" + c + "\n---\n"))
	}))
	defer srv.Close()
	hub, cache := t.TempDir(), t.TempDir()
	local := filepath.Join(hub, "models--l--Foo-loom", "snapshots", "abc")
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(local, "README.md"), []byte("---\nbase_model: q/Foo-GGUF\n---\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	newStore := func() *cardStore {
		return &cardStore{hubDir: hub, cacheDir: cache, baseURL: srv.URL, http: srv.Client()}
	}
	s := newStore()
	for _, tc := range []struct {
		repo, origin, derived string
		wantErr               bool
	}{
		{repo: "q/Foo-GGUF", origin: "org/foo"},
		{repo: "l/Foo-loom", origin: "org/foo"}, // only exists in the hub cache
		{repo: "q/Foo-Tuned-GGUF", origin: "t/foo-tuned", derived: "org/Foo"},
		{repo: "q/Silent-GGUF"},
		{repo: "q/Orphan-GGUF", wantErr: true},
		{repo: "a/Loop", wantErr: true},
		{repo: "../etc", wantErr: true},
	} {
		o, d, err := s.lineage(context.Background(), tc.repo)
		if o != tc.origin || d != tc.derived || (err != nil) != tc.wantErr {
			t.Errorf("%s: %q, %q, %v", tc.repo, o, d, err)
		}
	}
	before := hits.Load()
	if _, _, err := newStore().lineage(context.Background(), "q/Foo-GGUF"); err != nil || hits.Load() != before {
		t.Errorf("cards were not served from the disk cache (err %v)", err)
	}
}

func TestModified(t *testing.T) {
	for _, tc := range []struct {
		origin, from string
		want         bool
	}{{"org/foo-it", "Org/Foo", false}, {"t/foo-tuned", "org/Foo", true}, {"org/foo", "", false}} {
		if got := (&Artifact{Origin: tc.origin, DerivedFrom: tc.from}).modified(); got != tc.want {
			t.Errorf("%+v: %v", tc, got)
		}
	}
}

func TestOriginOnlySplits(t *testing.T) {
	mk := func(id, origin string, bits float64) *Artifact {
		return &Artifact{IDs: []string{id}, Family: "foo", Origin: origin, bits: bits}
	}
	for _, tc := range []struct {
		a, b string
		want bool
	}{{"org/foo", "org/foo", true}, {"org/foo", "other/foo", false}, {"org/foo", "", true}} {
		small := mk("small", tc.b, 4)
		analyze([]*Artifact{small, mk("big", tc.a, 8)}, false)
		if small.Delete != tc.want {
			t.Errorf("origins %q, %q: delete %v", tc.a, tc.b, small.Delete)
		}
	}
}
