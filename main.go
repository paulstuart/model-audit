// model-audit finds redundant models on a Lemonade server. It prints them as a
// table, or writes a shell script of delete commands or a JSON report. It never
// deletes anything itself.
//
// Results go to stdout or the named files; commentary goes to stderr.
//
// The API key, if any, is read from LEMONADE_API_KEY.
package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"text/tabwriter"
	"time"

	"golang.org/x/term"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx); err != nil {
		fmt.Fprintln(os.Stderr, "model-audit:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context) error {
	base := flag.String("base-url", "http://localhost:13305", "Lemonade base URL")
	out := flag.String("out", "", "write the delete script to this file instead of printing a table (- for stdout)")
	jsonOut := flag.String("json", "", "write every verdict as JSON to this file instead of printing a table (- for stdout)")
	all := flag.Bool("all", false, "include every kept model in the table")
	ignoreRecipe := flag.Bool("ignore-recipe", false, "let a model on one engine replace one on another")
	aiModel := flag.String("ai", "", "ask this already loaded model for cross-family suggestions")
	cards := flag.Bool("cards", false, "read model cards for lineage and purpose, fetching missing ones from Hugging Face")
	hubDir := flag.String("hub-dir", "/var/lib/lemonade/.cache/huggingface/hub", "Hugging Face hub cache to look for cards in first")
	timeout := flag.Duration("timeout", 10*time.Minute, "overall time limit")
	flag.Parse()
	if flag.NArg() > 0 {
		return fmt.Errorf("unexpected argument %q", flag.Arg(0))
	}
	if *out == "-" && *jsonOut == "-" {
		return errors.New("-out and -json can't both write to stdout")
	}
	u, err := url.Parse(*base)
	if err != nil {
		return err
	}
	if u.Hostname() == "" {
		return fmt.Errorf("-base-url %q has no host", *base)
	}

	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	c := &client{base: *base, apiKey: os.Getenv("LEMONADE_API_KEY"), http: &http.Client{}}

	models, err := c.models(ctx)
	if err != nil {
		return err
	}
	loaded, err := c.loaded(ctx)
	if err != nil {
		return err
	}
	// If a loaded name can't be matched, it can't be protected either.
	known := map[string]bool{}
	for _, m := range models {
		known[m.ID] = true
	}
	for id := range loaded {
		if !known[id] {
			return fmt.Errorf("loaded model %q is not in the inventory; refusing to continue", id)
		}
	}

	arts := collect(models, loaded)
	if *cards {
		store, err := newCardStore(*hubDir)
		if err != nil {
			return err
		}
		addCards(ctx, store, arts)
	}
	analyze(arts, *ignoreRecipe)
	if *aiModel != "" {
		// Asking for an unloaded model would make the server load it, possibly
		// evicting one that is in use.
		if !loaded[*aiModel] {
			return fmt.Errorf("-ai model %q is not loaded", *aiModel)
		}
		rejected, err := aiRefine(ctx, c, *aiModel, arts)
		if err != nil {
			return fmt.Errorf("AI pass: %w", err)
		}
		if rejected > 0 {
			fmt.Fprintf(os.Stderr, "ignored %d AI suggestion(s) that failed the guardrails\n", rejected)
		}
	}

	if *out != "" {
		if err := writeOutput(*out, script(arts, u), 0o755); err != nil {
			return err
		}
	}
	if *jsonOut != "" {
		b, err := json.MarshalIndent(arts, "", "  ")
		if err != nil {
			return err
		}
		if err := writeOutput(*jsonOut, append(b, '\n'), 0o644); err != nil {
			return err
		}
	}
	if *out == "" && *jsonOut == "" {
		width := 0 // unlimited, so that piped output is complete
		if fd := int(os.Stdout.Fd()); term.IsTerminal(fd) {
			if w, _, err := term.GetSize(fd); err == nil {
				width = w
			}
		}
		if err := writeOutput("-", table(arts, *all, width), 0); err != nil {
			return err
		}
	}
	fmt.Fprintln(os.Stderr, totals(arts))
	return nil
}

func writeOutput(name string, b []byte, perm os.FileMode) error {
	if name == "-" {
		_, err := os.Stdout.Write(b)
		return err
	}
	return os.WriteFile(name, b, perm)
}

func sizeText(gb float64) string {
	if gb == 0 {
		return "size unknown"
	}
	return fmt.Sprintf("%.1f GB", gb)
}

// oneLine collapses whitespace in server- or AI-supplied text, so that it can't
// break out of a table row or a comment.
func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

// row is one table line. Every column but the comment is a single word, so the
// table can be split on whitespace; "-" marks an empty one.
type row struct{ action, gb, model, why, other, comment string }

// rows returns one row per registration of a. Shared weights are sized on the
// first row only, so the GB column can be summed.
func (a *Artifact) rows() []row {
	first := row{a.action(), "-", a.IDs[0], a.Why, a.Other, a.Comment}
	if a.SizeGB > 0 {
		first.gb = fmt.Sprintf("%.1f", a.SizeGB)
	}
	if !a.Delete {
		var notes []string
		if a.modified() {
			// Where it came from says more than how it ranked, except that
			// being in use must stay visible.
			if a.Protected {
				notes = append(notes, a.Why)
			}
			first.why, first.other = "based-on", a.DerivedFrom
			if a.Summary != "" {
				notes = append(notes, a.Summary)
			}
		} else if a.Comment != "" {
			notes = append(notes, a.Comment)
		}
		if a.CardError != "" {
			notes = append(notes, "no lineage: "+a.CardError)
		}
		first.comment = strings.Join(notes, "; ")
	}
	out := []row{first}
	for _, id := range a.IDs[1:] {
		out = append(out, row{first.action, "-", id, "same-weights", a.IDs[0], ""})
	}
	return out
}

// table lists deletions, then suggestions, then kept models: those with
// something to say about their card, or every one if all is set. A positive
// width fits the table to a terminal of that size; see fit.
func table(arts []*Artifact, all bool, width int) []byte {
	var buf bytes.Buffer
	tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ACTION\tGB\tMODEL\tWHY\tOTHER\tCOMMENT")
	for _, action := range []string{"delete", "suggest", "keep"} {
		for _, a := range arts {
			if a.action() != action || (action == "keep" && !all && !a.modified() && a.CardError == "") {
				continue
			}
			for _, r := range a.rows() {
				fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", r.action, r.gb, oneLine(r.model),
					cmp.Or(r.why, "-"), cmp.Or(oneLine(r.other), "-"), cmp.Or(oneLine(r.comment), "-"))
			}
		}
	}
	tw.Flush() // a bytes.Buffer can't fail
	if width <= 0 {
		return buf.Bytes()
	}
	return []byte(fit(buf.String(), width))
}

// minComment is the narrowest comment column worth reading.
const minComment = 50

// fit cuts lines to width. If that would leave too little of the comment
// column, comments move to an indented line of their own.
func fit(tbl string, width int) string {
	header, _, _ := strings.Cut(tbl, "\n")
	col := strings.Index(header, "COMMENT")
	below := width-col < minComment
	var b strings.Builder
	for i, l := range strings.Split(strings.TrimSuffix(tbl, "\n"), "\n") {
		r := []rune(l)
		if !below || len(r) < col {
			b.WriteString(truncate(l, width) + "\n")
			continue
		}
		b.WriteString(truncate(strings.TrimRight(string(r[:col]), " "), width) + "\n")
		if c := string(r[col:]); i > 0 && c != "-" {
			b.WriteString(truncate("        "+c, width) + "\n")
		}
	}
	return b.String()
}

func totals(arts []*Artifact) string {
	var del, ai int
	var gb float64
	for _, a := range arts {
		switch a.action() {
		case "suggest":
			ai++
		case "delete":
			del++
			gb += a.SizeGB
		}
	}
	s := fmt.Sprintf("%d of %d local models redundant, up to %.1f GB reclaimable", del, len(arts), gb)
	if ai > 0 {
		s += fmt.Sprintf(", plus %d AI suggestion(s)", ai)
	}
	return s
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func comment(s string) string { return "# " + oneLine(s) + "\n" }

// removeFunc deletes every registration of one set of weights, unless any of
// them is loaded by the time the script runs. It uses the JSON status because
// the text one runs long names into the next column. Whitespace is dropped so
// that the match doesn't depend on how the JSON is laid out.
const removeFunc = `
# remove NAME...: delete all names for one set of weights, unless one is loaded.
remove() {
  loaded=$(lemonade status --json) || { echo "can't get server status, stopping" >&2; exit 1; }
  loaded=$(printf '%s' "$loaded" | tr -d '[:space:]')
  case $loaded in
    *'"models":['*) ;;
    *) echo "unexpected server status, stopping" >&2; exit 1 ;;
  esac
  for name; do
    case $loaded in
      *"\"model_name\":\"$name\""*) echo "skipping $name: loaded" >&2; return 0 ;;
    esac
  done
  for name; do
    lemonade delete "$name"
  done
}
`

// script renders the delete commands. They are pinned to the audited server,
// and AI suggestions are commented out so each needs a deliberate opt-in.
func script(arts []*Artifact, u *url.URL) []byte {
	port := u.Port()
	if port == "" {
		port = "80"
		if u.Scheme == "https" {
			port = "443"
		}
	}
	var b bytes.Buffer
	b.WriteString("#!/bin/sh\n# Generated by model-audit. Review, remove what you want to keep, then run with --yes.\n")
	b.WriteString("set -eu\n")
	b.WriteString("if [ \"${1:-}\" != --yes ]; then\n  echo \"review $0, then run it with --yes\" >&2\n  exit 1\nfi\n")
	fmt.Fprintf(&b, "export LEMONADE_HOST=%s LEMONADE_PORT=%s\n", shellQuote(u.Hostname()), shellQuote(port))
	b.WriteString(removeFunc)
	for _, a := range arts {
		if !a.Delete {
			continue
		}
		b.WriteString("\n" + comment(fmt.Sprintf("%s, %s: %s", a.Family, sizeText(a.SizeGB), strings.TrimSuffix(a.Why+" "+a.Other+": "+a.Comment, ": "))))
		line := "remove"
		for _, id := range a.IDs {
			line += " " + shellQuote(id)
		}
		if a.FromAI {
			line = "# " + oneLine(line)
		}
		b.WriteString(line + "\n")
	}
	return b.Bytes()
}
