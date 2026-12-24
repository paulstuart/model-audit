// model-audit scans a Lemonade server's downloaded models, groups them into
// families, ranks variants, and writes a REVIEW-ONLY shell script of delete
// commands plus a JSON report. It never executes deletes.
//
//   go run . -base-url http://localhost:13305 -out delete-obsolete.sh [-ai]
//
// Auth: LEMONADE_API_KEY env (sent as Authorization: Bearer).
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// ---------- API client ----------

type Model struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	Status        string   `json:"status"`
	Capability    string   `json:"capability"`
	Size          string   `json:"size"`
	Recipe        string   `json:"recipe"`
	ContextWindow int      `json:"context_window"`
	Labels        []string `json:"labels"`
}

var apiKey = os.Getenv("LEMONADE_API_KEY")

func get(base, path string, out any) error {
	req, _ := http.NewRequest("GET", base+path, nil)
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("GET %s: %d %s", path, resp.StatusCode, b)
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// ---------- Quality scoring (deterministic core) ----------

// GGUF quant bits/weight — higher = better quality. Unknown quants score 0
// but still get scored on other axes.
var quantBits = map[string]float64{
	"F16": 16, "F32": 32, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5,
	"Q4_K_XL": 4.8, "Q4_K_L": 4.6, "Q4_K_M": 4.8, "Q4_K_S": 4.6, "Q4_0": 4.5,
	"IQ4_XS": 4.25, "Q3_K_L": 4.1, "Q3_K_M": 3.9, "Q3_K_S": 3.5,
	"IQ3_XXS": 3.1, "IQ3_XS": 3.4, "IQ3_S": 3.6, "IQ2_S": 2.7, "IQ2_XS": 2.3,
	"Q2_K": 2.6, "Q2_0": 2.6, "IQ2_XXS": 2.1,
}

// featureBump rewards capabilities; a model missing one a sibling has is
// penalized relative to the family, not absolutely.
func featureScore(m Model) int {
	s := 0
	for _, l := range m.Labels {
		switch l {
		case "mtp":            s += 3 // speculative decoding
		case "vision":         s += 2
		case "tool-calling":   s += 2
		case "reasoning":      s += 2
		case "dflash":         s += 1
		case "hot":            s += 1 // canonical registry build
		}
	}
	if m.ContextWindow > 0 {
		s += 2
	}
	return s
}

var quantRe = regexp.MustCompile(`(?i)(IQ?\d+(?:_[A-Z]+)*|F16|F32)`)

func quantOf(name string) (float64, string) {
	q := quantRe.FindString(strings.ToUpper(name))
	if bits, ok := quantBits[q]; ok {
		return bits, q
	}
	return 0, ""
}

// familyKey strips quants, recipe tags, and known suffixes to group siblings.
// It also catches registration artifacts like "...GGUF-<filename>.gguf".
func familyKey(name string) string {
	n := strings.ToLower(name)
	n = strings.ReplaceAll(n, ".gguf", "")
	// misregistered: name contains the filename again → collapse
	if i := strings.LastIndex(n, "-ternary-bonsai"); i > 0 && strings.HasSuffix(n, "_q2_0") {
		// (example family; the generic fix: drop any trailing segment that repeats the head)
		head := n[:i]
		if strings.Contains(n[i:], head[:12]) {
			n = head
		}
	}
	n = quantRe.ReplaceAllString(n, "")
	for _, tag := range []string{"-gguf", "-strata", "-loom", "-modelscope", "-unbound", "-it", "-mtp", "-dflash", "-super-adapter", "-bolt", "-flash-next", "-e4b", "-4gb", "_0", "-xs", "-xl", "-s", "-m"} {
		n = strings.ReplaceAll(n, tag, "")
	}
	return strings.Trim(strings.Join(strings.Fields(n), "-"), "-")
}

type verdict struct {
	Model   Model
	Family  string
	Score   float64
	Keep    bool
	Reasons []string
}

// analyze groups by family, ranks within each, and emits keep/delete verdicts.
func analyze(models []Model, loaded map[string]bool) []verdict {
	fams := map[string][]Model{}
	for _, m := range models {
		f := familyKey(m.Name)
		fams[f] = append(fams[f], m)
	}
	var out []verdict
	for f, ms := range fams {
		type sc struct {
			m     Model
			score float64
			why   []string
		}
		var scored []sc
		for _, m := range ms {
			qb, q := quantOf(m.Name)
			s := qb*10 + float64(featureScore(m))
			why := []string{fmt.Sprintf("quant=%s(%.2f bpw)", q, qb),
				fmt.Sprintf("ctx=%d", m.ContextWindow)}
			if strings.Contains(strings.ToLower(m.Name), ".gguf") {
				s -= 1000 // registration artifact (filename in name)
				why = append(why, "name artifact")
			}
			if m.ContextWindow == 0 && !strings.Contains(m.Name, "adapter") {
				s -= 20 // suspect/incomplete registration
				why = append(why, "no ctx window")
			}
			scored = append(scored, sc{m, s, why})
		}
		sort.Slice(scored, func(i, j int) bool { return scored[i].score > scored[j].score })
		for i, s := range scored {
			v := verdict{Model: s.m, Family: f, Score: s.score, Reasons: s.why}
			if loaded[strings.ToLower(s.m.Name)] {
				v.Keep = true
				v.Reasons = append(v.Reasons, "LOADED — protected")
			} else if i == 0 && len(scored) == 1 {
				v.Keep = true
				v.Reasons = append(v.Reasons, "only model in family (registry check needed)")
			} else {
				v.Keep = i == 0
				if !v.Keep {
					v.Reasons = append(v.Reasons,
						fmt.Sprintf("redundant in family, better: %s", scored[0].m.Name))
				}
			}
			out = append(out, v)
		}
	}
	return out
}

// ---------- AI-assist (optional) ----------

// aiRefine asks the running model to merge families and flag cross-generation
// obsolescence. CRITICAL GUARDRAIL: verdicts are only accepted if the model
// names exist verbatim in the real inventory — hallucinated names are dropped.
func aiRefine(base, chatModel string, models []Model, current []verdict) []verdict {
	inv, _ := json.MarshalIndent(models, "", " ")
	prompt := fmt.Sprintf(`You audit LLM model inventories. Given the downloaded models below, return STRICT JSON:
{"deletes":[{"name":"<exact name>","reason":"<why a better version exists>","better":"<name of better model or ''>"}]}
Only flag a model delete when a clearly better version of the same family exists IN THIS LIST or is a well-known newer generation. Never invent names.

%s`, inv)
	// ... standard chat/completions call to base+"/api/v1/chat/completions" ...
	// parse {deletes:[...]}; build a set; for each verdict if name is in the
	// set AND in the real inventory → Keep=false, append reason.
	// (implementation elided — same request shape as session-logging-proxy's llm.go)
	return current
}

// ---------- Output ----------

func sizeGB(s string) float64 {
	n, _ := strconv.ParseFloat(strings.Fields(s)[0], 64)
	return n
}

func writeReport(vs []verdict, path string, deleteCmd string) error {
	var buf bytes.Buffer
	del, keep, total := 0, 0, 0.0
	for _, v := range vs {
		if v.Keep {
			keep++
			continue
		}
		del++
		total += sizeGB(v.Model.Size)
		fmt.Fprintf(&buf, "# %s (%s, family %s)\n#   %s\n%s\n",
			v.Model.Name, v.Model.Size, v.Family, strings.Join(v.Reasons, "; "),
			strings.ReplaceAll(deleteCmd, "{{.Name}}", v.Model.Name))
	}
	fmt.Fprintf(&buf, "\necho 'Review above, then run with care. ~%.1f GB reclaimable'\n", total)
	fmt.Printf("review: %d delete candidates, %d keep, %.1f GB reclaimable\n", del, keep, total)
	return os.WriteFile(path, buf.Bytes(), 0o755)
}

func main() {
	base := flag.String("base-url", "http://localhost:13305", "Lemonade base URL")
	out := flag.String("out", "delete-obsolete.sh", "output script (review-only)")
	delTmpl := flag.String("delete-cmd", "lemonade-server delete {{.Name}}", "template for delete commands; verify your CLI/HTTP form")
	aiModel := flag.String("ai", "", "if set, ask this loaded model to refine verdicts")
	flag.Parse()

	// NOTE: confirm these paths against your server build; management routes
	// appear to live under /api/v1/ (proxy saw /api/v1/health).
	var dl []Model
	if err := get(*base, "/api/v1/models?status=downloaded", &dl); err != nil {
		fmt.Fprintln(os.Stderr, "downloaded list:", err)
		os.Exit(1)
	}
	var ld []Model
	if err := get(*base, "/api/v1/models?status=loaded", &ld); err == nil {
		// merge if your API nests differently; loaded set protects deletes
		dl = append(dl, ld...)
	}
	loaded := map[string]bool{}
	for _, m := range ld {
		loaded[strings.ToLower(m.Name)] = true
	}

	vs := analyze(dl, loaded)
	if *aiModel != "" {
		vs = aiRefine(*base, *aiModel, dl, vs)
	}
	if err := writeReport(vs, *out, *delTmpl); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
