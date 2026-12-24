package main

import (
	"context"
	"errors"
	"fmt"
	"html"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

const (
	cardMaxAge   = 30 * 24 * time.Hour
	cardMaxBytes = 1 << 20
	cardFetches  = 6 // concurrent lookups
	maxLineage   = 6
)

// card is what the audit takes from a model's README.
type card struct {
	Base    string // first base_model, "owner/repo", or empty
	Summary string // first paragraph of prose
}

// cardStore finds model cards in Lemonade's hub cache, then in our own cache,
// then on Hugging Face. It is safe for concurrent use.
type cardStore struct {
	hubDir   string
	cacheDir string
	baseURL  string
	http     *http.Client

	mu   sync.Mutex
	memo map[string]func() (card, error)
}

var repoRe = regexp.MustCompile(`^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$`)

func (s *cardStore) get(ctx context.Context, repo string) (card, error) {
	key := strings.ToLower(repo)
	s.mu.Lock()
	if s.memo == nil {
		s.memo = map[string]func() (card, error){}
	}
	f := s.memo[key]
	if f == nil {
		f = sync.OnceValues(func() (card, error) {
			b, err := s.read(ctx, repo)
			if err != nil {
				return card{}, err
			}
			return parseCard(string(b)), nil
		})
		s.memo[key] = f
	}
	s.mu.Unlock()
	return f()
}

func (s *cardStore) read(ctx context.Context, repo string) ([]byte, error) {
	// The repo becomes part of a file path and a URL.
	if !repoRe.MatchString(repo) {
		return nil, fmt.Errorf("%q is not a Hugging Face repository", repo)
	}
	flat := strings.ReplaceAll(repo, "/", "--")
	if s.hubDir != "" {
		if b := newestFile(filepath.Join(s.hubDir, "models--"+flat, "snapshots", "*", "README.md")); b != nil {
			return b, nil
		}
	}
	cached := filepath.Join(s.cacheDir, strings.ToLower(flat)+".md")
	if fi, err := os.Stat(cached); err == nil && time.Since(fi.ModTime()) < cardMaxAge {
		return os.ReadFile(cached)
	}

	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.baseURL+"/"+repo+"/raw/main/README.md", nil)
	if err != nil {
		return nil, err
	}
	resp, err := s.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("card for %s: %s", repo, resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, cardMaxBytes))
	if err != nil {
		return nil, err
	}
	// The cache is an optimization; failing to write it is not an error.
	if os.MkdirAll(s.cacheDir, 0o755) == nil {
		_ = os.WriteFile(cached, b, 0o644)
	}
	return b, nil
}

func newestFile(glob string) []byte {
	names, _ := filepath.Glob(glob)
	var best []byte
	var bestTime time.Time
	for _, n := range names {
		fi, err := os.Stat(n)
		if err != nil || fi.Size() > cardMaxBytes || (best != nil && !fi.ModTime().After(bestTime)) {
			continue
		}
		if b, err := os.ReadFile(n); err == nil {
			best, bestTime = b, fi.ModTime()
		}
	}
	return best
}

func parseCard(s string) card {
	s = strings.TrimPrefix(strings.ReplaceAll(s, "\r\n", "\n"), "\ufeff")
	var c card
	if rest, ok := strings.CutPrefix(s, "---\n"); ok {
		if front, body, ok := strings.Cut(rest, "\n---"); ok {
			c.Base = frontMatterValue(front, "base_model")
			s = body
		}
	}
	c.Summary = firstProse(s)
	return c
}

// frontMatterValue returns a top-level scalar, or the first item of a list. It
// covers the forms used for base_model, not YAML in general.
func frontMatterValue(front, key string) string {
	clean := func(v string) string {
		v, _, _ = strings.Cut(v, " #")
		return strings.Trim(strings.TrimSpace(v), `"'`)
	}
	lines := strings.Split(front, "\n")
	for i, l := range lines {
		v, ok := strings.CutPrefix(l, key+":")
		if !ok {
			continue
		}
		if v = clean(v); v != "" {
			v, _, _ = strings.Cut(strings.Trim(v, "[]"), ",")
			return clean(v)
		}
		for _, l := range lines[i+1:] {
			l = strings.TrimSpace(l)
			if l == "" || strings.HasPrefix(l, "#") {
				continue
			}
			if item, ok := strings.CutPrefix(l, "- "); ok {
				return clean(item)
			}
			break
		}
		return ""
	}
	return ""
}

var (
	noiseRe    = regexp.MustCompile("(?s)<!--.*?-->|<style.*?</style>|```.*?```")
	tagRe      = regexp.MustCompile(`(?s)<[^>]*>`)
	imageRe    = regexp.MustCompile(`!\[[^\]]*\]\([^)]*\)`)
	linkRe     = regexp.MustCompile(`\[([^\]]*)\]\([^)]*\)`)
	emphasisRe = regexp.MustCompile("\\*\\*|__|`")
	notProseRe = regexp.MustCompile(`^(#|>|\||[-*+] |\d+\. |={3}|-{3}|\$\$)`)
)

// firstProse returns the first real paragraph, skipping the banners, badges,
// headings, callouts, tables and lists that cards tend to open with.
func firstProse(s string) string {
	s = noiseRe.ReplaceAllString(s, "")
	s = tagRe.ReplaceAllString(s, "")
	s = imageRe.ReplaceAllString(s, "")
	s = linkRe.ReplaceAllString(s, "$1")
	s = html.UnescapeString(emphasisRe.ReplaceAllString(s, ""))
	var para []string
	for _, l := range append(strings.Split(s, "\n"), "") {
		l = strings.TrimSpace(l)
		if l != "" && !notProseRe.MatchString(l) {
			para = append(para, l)
			continue
		}
		// Navigation rows ("Website • Docs") have few words or many separators.
		text := strings.Join(strings.Fields(strings.Join(para, " ")), " ")
		if len(strings.Fields(text)) >= 8 && strings.Count(text, "•")+strings.Count(text, "|") < 2 {
			return text
		}
		para = nil
	}
	return ""
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return strings.TrimSpace(string(r[:n-1])) + "…"
}

// lineage follows base_model links from repo. Steps that keep the model's name
// are repackaging; origin is where those end. The first step to a differently
// named model makes it a derivative of that model. The names decide, because
// published relation tags (quantized, finetune, ...) are often wrong.
//
// origin is empty unless the whole chain could be read, so that a missing card
// never looks like a different origin.
func (s *cardStore) lineage(ctx context.Context, repo string) (origin, derivedFrom string, err error) {
	family := func(r string) string { f, _, _ := identity(r); return f }
	cur := repo
	for range maxLineage {
		c, err := s.get(ctx, cur)
		if err != nil {
			return "", "", err
		}
		switch {
		case c.Base == "" && cur == repo:
			return "", "", nil // no lineage stated
		case c.Base == "":
			return strings.ToLower(cur), "", nil
		case family(c.Base) != family(repo):
			return strings.ToLower(cur), c.Base, nil
		}
		cur = c.Base
	}
	return "", "", errors.New("base_model links of " + repo + " loop or are too deep")
}

// addCards fills in the card fields of every artifact that has a repository and
// returns how many cards or lineages could not be read.
func addCards(ctx context.Context, s *cardStore, arts []*Artifact) (missing int) {
	var wg sync.WaitGroup
	var mu sync.Mutex
	sem := make(chan struct{}, cardFetches)
	for _, a := range arts {
		if !repoRe.MatchString(a.Repo) {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			c, err := s.get(ctx, a.Repo)
			if err == nil {
				a.Summary = truncate(c.Summary, 300)
				a.Origin, a.DerivedFrom, err = s.lineage(ctx, a.Repo)
			}
			if err != nil {
				mu.Lock()
				missing++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return missing
}

func newCardStore(hubDir string) (*cardStore, error) {
	dir, err := os.UserCacheDir()
	if err != nil {
		return nil, err
	}
	return &cardStore{
		hubDir:   hubDir,
		cacheDir: filepath.Join(dir, "model-audit", "cards"),
		baseURL:  "https://huggingface.co",
		http:     &http.Client{},
	}, nil
}
