package main

import (
	"net/url"
	"os/exec"
	"strings"
	"testing"
)

func model(id, checkpoint string, ctx int, labels ...string) Model {
	return Model{ID: id, Checkpoint: checkpoint, Recipe: "llamacpp", Labels: labels,
		MaxContextWindow: ctx, SizeGB: 10, Downloaded: true}
}

func audit(loaded string, ignoreRecipe bool, ms ...Model) map[string]*Artifact {
	arts := collect(ms, map[string]bool{loaded: true})
	analyze(arts, ignoreRecipe)
	out := map[string]*Artifact{}
	for _, a := range arts {
		for _, id := range a.IDs {
			out[id] = a
		}
	}
	return out
}

func TestIdentity(t *testing.T) {
	for _, tc := range []struct{ checkpoint, family, quant, key string }{
		{"unsloth/Foo-27B-GGUF:UD-Q4_K_XL", "foo-27b", "Q4_K_XL", "unsloth/foo-27b-gguf:ud-q4_k_xl"},
		{"unsloth/Foo-27B-GGUF:Foo-27B-UD-Q4_K_XL.gguf", "foo-27b", "Q4_K_XL", "unsloth/foo-27b-gguf:ud-q4_k_xl"},
		{"unsloth/Foo-27B-GGUF:UD-Q4_K_XL/Foo-27B-UD-Q4_K_XL-00001-of-00004.gguf", "foo-27b", "Q4_K_XL", "unsloth/foo-27b-gguf:ud-q4_k_xl"},
		{"loom-fun/unsloth-Foo-27B-UD-Q8_K_XL-loom", "foo-27b", "Q8_K_XL", "loom-fun/unsloth-foo-27b-ud-q8_k_xl-loom:"},
		{"x/Foo-27B-Uncensored-GGUF:Q8_0", "foo-27b-uncensored", "Q8_0", "x/foo-27b-uncensored-gguf:q8_0"},
		{"d3:flash", "d3", "", "d3:flash"},
	} {
		f, q, k := identity(tc.checkpoint)
		if f != tc.family || q != tc.quant || k != tc.key {
			t.Errorf("identity(%q) = %q, %q, %q", tc.checkpoint, f, q, k)
		}
	}
}

func TestAnalyze(t *testing.T) {
	q8 := model("q8", "u/Foo-GGUF:Q8_0", 1000, "vision")
	q4 := model("q4", "u/Foo-GGUF:Q4_K_M", 1000)
	otherEngine := q4
	otherEngine.Recipe = "gufo"
	for name, tc := range map[string]struct {
		loaded       string
		ignoreRecipe bool
		small        Model
		wantDelete   bool
	}{
		"lower quant":                 {small: q4, wantDelete: true},
		"loaded":                      {small: q4, loaded: "q4"},
		"longer context":              {small: model("q4", "u/Foo-GGUF:Q4_K_M", 2000)},
		"extra capability":            {small: model("q4", "u/Foo-GGUF:Q4_K_M", 1000, "tool-calling")},
		"bookkeeping label":           {small: model("q4", "u/Foo-GGUF:Q4_K_M", 1000, "custom"), wantDelete: true},
		"fine-tune":                   {small: model("q4", "u/Foo-Uncensored-GGUF:Q4_K_M", 1000)},
		"unknown quant":               {small: model("q4", "u/Foo-GGUF:Q2_0", 1000)},
		"different engine":            {small: otherEngine},
		"different engine, ignored":   {small: otherEngine, ignoreRecipe: true, wantDelete: true},
		"exact tie from another repo": {small: model("q4", "v/Foo-GGUF:Q8_0", 1000, "vision"), wantDelete: true},
	} {
		t.Run(name, func(t *testing.T) {
			got := audit(tc.loaded, tc.ignoreRecipe, tc.small, q8)
			if got["q8"].Delete == got["q4"].Delete && tc.wantDelete {
				t.Fatalf("want exactly one deletion: q8 %+v, q4 %+v", got["q8"], got["q4"])
			}
			if !tc.wantDelete && (got["q8"].Delete || got["q4"].Delete) {
				t.Fatalf("want none deleted: q8 %+v, q4 %+v", got["q8"], got["q4"])
			}
		})
	}
}

func TestSharedWeightsAreOneArtifact(t *testing.T) {
	a := model("a", "u/Foo-GGUF:Q4_K_M", 1000)
	b := model("b", "u/Foo-GGUF:Foo-Q4_K_M.gguf", 1000)
	got := audit("b", false, a, b, model("best", "u/Foo-GGUF:Q8_0", 1000))
	if got["a"] != got["b"] {
		t.Fatal("same weights not merged")
	}
	if got["a"].Delete {
		t.Error("a shares weights with loaded b and must be protected")
	}
	if got["a"].SizeGB != 10 {
		t.Errorf("shared size counted as %v", got["a"].SizeGB)
	}
}

func TestCollectSkipsAndProtects(t *testing.T) {
	cloud := model("cloud", "Foo-Q4_K_M", 1)
	cloud.Recipe = "cloud"
	absent := model("absent", "u/Foo-GGUF:Q3_K_M", 1)
	absent.Downloaded = false
	kit := Model{ID: "kit", Recipe: "collection.omni", Components: []string{"q4"}, Downloaded: true}
	got := audit("", false, cloud, absent, kit,
		model("q4", "u/Foo-GGUF:Q4_K_M", 1), model("q8", "u/Foo-GGUF:Q8_0", 1))
	if len(got) != 2 {
		t.Errorf("got %d artifacts, want 2", len(got))
	}
	if got["q4"].Delete {
		t.Error("collection member marked for deletion")
	}
}

func TestSuggestionGuardrails(t *testing.T) {
	arts := []*Artifact{{IDs: []string{"old"}}, {IDs: []string{"new", "alias"}}, {IDs: []string{"live"}, Protected: true}}
	sugg, err := parseSuggestions("<think>{hm}</think>```json\n" + `{"deletes":[
		{"name":"old","better":"new"},
		{"name":"new","better":"old"},
		{"name":"new","better":"alias"},
		{"name":"new","better":"imaginary"},
		{"name":"imaginary","better":"new"},
		{"name":"live","better":"new"}]}` + "\n```")
	if err != nil {
		t.Fatal(err)
	}
	if n := applySuggestions(arts, sugg); n != 5 {
		t.Errorf("rejected %d, want 5", n)
	}
	if !arts[0].Delete || arts[1].Delete || arts[2].Delete {
		t.Error("wrong models flagged")
	}
}

func TestScript(t *testing.T) {
	u, _ := url.Parse("http://box:9000")
	s := string(script([]*Artifact{
		{IDs: []string{"it's; rm x"}, Delete: true, Reason: "why"},
		{IDs: []string{"ai"}, Delete: true, FromAI: true, Reason: "line\nrm -rf x"},
		{IDs: []string{"kept"}},
	}, u))
	for _, want := range []string{"LEMONADE_HOST='box' LEMONADE_PORT='9000'",
		`lemonade delete 'it'\''s; rm x'`, "\n# lemonade delete 'ai'\n"} {
		if !strings.Contains(s, want) {
			t.Errorf("missing %q in:\n%s", want, s)
		}
	}
	if strings.Contains(s, "\nrm") || strings.Contains(s, "kept") {
		t.Errorf("unexpected content:\n%s", s)
	}
	if out, err := exec.Command("sh", "-c", s).CombinedOutput(); err == nil {
		t.Errorf("script ran without --yes: %s", out)
	}
}
