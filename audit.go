package main

import (
	"cmp"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"
)

// quantBits is approximate bits per weight, used only to order variants of one
// model. Quants missing here (including natively low-bit formats such as Q1_0
// and Q2_0, which aren't comparable) are "unknown" and never judged.
var quantBits = map[string]float64{
	"F32": 32, "F16": 16, "BF16": 16,
	"Q8_K_XL": 9, "Q8_0": 8.5,
	"Q6_K_XL": 6.8, "Q6_K": 6.6,
	"Q5_K_XL": 5.8, "Q5_K_L": 5.75, "Q5_K_M": 5.7, "Q5_K_S": 5.57, "Q5_1": 5.9, "Q5_0": 5.5,
	"Q4_K_XL": 5, "Q4_K_L": 4.95, "Q4_K_M": 4.89, "Q4_K_S": 4.67, "Q4_1": 4.9, "Q4_0": 4.6,
	"IQ4_NL": 4.6, "IQ4_XS": 4.46,
	"Q3_K_XL": 4.35, "Q3_K_L": 4.3, "Q3_K_M": 4, "Q3_K_S": 3.64,
	"IQ3_M": 3.76, "IQ3_S": 3.66, "IQ3_XS": 3.5, "IQ3_XXS": 3.25,
	"Q2_K_XL": 3.3, "Q2_K_L": 3.2, "Q2_K": 3.16,
	"IQ2_M": 2.93, "IQ2_S": 2.74, "IQ2_XS": 2.59, "IQ2_XXS": 2.38,
	"IQ1_M": 2.15, "IQ1_S": 2,
}

var (
	quantRe = regexp.MustCompile(`^(I?Q\d(_[A-Z0-9]+)*|BF16|F16|F32)$`)
	shardRe = regexp.MustCompile(`-\d{5}-of-\d{5}$`)
)

// packaging tokens say how a model was packed, not which model it is.
// Fine-tune words (uncensored, adapter, dflash, ...) must NOT be added: those
// are different models. An MTP build is guarded by its "mtp" label instead.
var packaging = map[string]bool{"gguf": true, "loom": true, "mtp": true, "ud": true, "unsloth": true}

// capabilities are the labels whose loss makes a variant worse. Other labels
// ("custom", "hot", "llamacpp", ...) are bookkeeping.
var capabilities = map[string]bool{
	"vision": true, "tool-calling": true, "reasoning": true, "mtp": true, "dflash": true,
	"image": true, "edit": true, "embeddings": true, "reranking": true,
	"transcription": true, "realtime-transcription": true, "tts": true,
}

func findQuant(s string) string {
	for _, tok := range strings.Split(strings.ToUpper(s), "-") {
		if quantRe.MatchString(tok) {
			return tok
		}
	}
	return ""
}

// identity derives, from a checkpoint, the model family, the quant, and a key
// that is equal for registrations backed by the same weights. The checkpoint is
// used rather than the ID because IDs are free text and can be misleading.
func identity(checkpoint string) (family, quant, key string) {
	repo, variant, _ := strings.Cut(checkpoint, ":")

	var keep []string
	for _, tok := range strings.Split(strings.ToLower(path.Base(repo)), "-") {
		if !packaging[tok] && !quantRe.MatchString(strings.ToUpper(tok)) {
			keep = append(keep, tok)
		}
	}
	family = strings.Join(keep, "-")

	// "Q8_0", "X-Q8_0.gguf" and "Q8_0/X-Q8_0-00001-of-00002.gguf" are the same.
	v := ""
	if variant != "" {
		v = strings.TrimSuffix(strings.ToLower(path.Base(variant)), ".gguf")
		v = shardRe.ReplaceAllString(v, "")
		v = strings.TrimPrefix(v, family+"-")
	}
	if quant = findQuant(v); quant == "" {
		quant = findQuant(path.Base(repo))
	}
	return family, quant, strings.ToLower(repo) + ":" + v
}

// Artifact is one set of weights on disk and every registration that uses it.
// Lemonade keeps a file while another registration needs it, so registrations
// sharing weights are kept or deleted together.
type Artifact struct {
	IDs          []string `json:"ids"`
	Family       string   `json:"family"`
	Quant        string   `json:"quant,omitempty"`
	SizeGB       float64  `json:"size_gb,omitempty"`
	Context      int      `json:"max_context_window,omitempty"`
	Capabilities []string `json:"capabilities,omitempty"`
	Recipes      []string `json:"recipes"`
	Protected    bool     `json:"protected,omitempty"`
	Delete       bool     `json:"delete"`
	FromAI       bool     `json:"from_ai,omitempty"`
	Why          string   `json:"why"`             // one word, such as "covered-by"
	Other        string   `json:"other,omitempty"` // the model Why refers to
	Comment      string   `json:"comment,omitempty"`

	// From the checkpoint and, with -cards, the model card.
	Repo        string `json:"repo,omitempty"`
	Origin      string `json:"origin,omitempty"`       // model this is a packaging of
	DerivedFrom string `json:"derived_from,omitempty"` // differently named model it builds on
	Summary     string `json:"summary,omitempty"`
	CardError   string `json:"card_error,omitempty"`

	bits float64
}

func (a *Artifact) action() string {
	switch {
	case a.FromAI:
		return "suggest"
	case a.Delete:
		return "delete"
	}
	return "keep"
}

// modified reports whether someone other than the base model's publisher made
// this. A publisher's own steps, such as Foo-Base to Foo, aren't of interest.
func (a *Artifact) modified() bool {
	return a.DerivedFrom != "" &&
		!strings.EqualFold(path.Dir(a.DerivedFrom), path.Dir(a.Origin))
}

func addUnique(s []string, v string) []string {
	if slices.Contains(s, v) {
		return s
	}
	return append(s, v)
}

// collect turns the inventory into artifacts, dropping entries that occupy no
// managed local disk: cloud models, collections and user-managed extra files.
func collect(models []Model, loaded map[string]bool) []*Artifact {
	inCollection := map[string]bool{}
	for _, m := range models {
		for _, c := range m.Components {
			inCollection[c] = true
		}
	}
	byKey := map[string]*Artifact{}
	var out []*Artifact
	for _, m := range models {
		if !m.Downloaded || m.Checkpoint == "" || m.Recipe == "cloud" ||
			strings.HasPrefix(m.Recipe, "collection") || strings.HasPrefix(m.ID, "extra.") {
			continue
		}
		family, quant, key := identity(m.Checkpoint)
		a := byKey[key]
		if a == nil {
			repo, _, _ := strings.Cut(m.Checkpoint, ":")
			a = &Artifact{Repo: repo, Family: family, Quant: quant, bits: quantBits[quant]}
			byKey[key] = a
			out = append(out, a)
		}
		a.IDs = append(a.IDs, m.ID)
		a.SizeGB = max(a.SizeGB, m.SizeGB)
		a.Context = max(a.Context, m.MaxContextWindow)
		a.Recipes = addUnique(a.Recipes, m.Recipe)
		for _, l := range m.Labels {
			if capabilities[l] {
				a.Capabilities = addUnique(a.Capabilities, l)
			}
		}
		switch {
		case loaded[m.ID]:
			a.Protected, a.Why = true, "loaded"
		case inCollection[m.ID] && !a.Protected:
			a.Protected, a.Why = true, "in-collection"
		}
	}
	for _, a := range out {
		slices.Sort(a.IDs)
		slices.Sort(a.Capabilities)
		slices.Sort(a.Recipes)
	}
	return out
}

func superset(a, b []string) bool {
	return !slices.ContainsFunc(b, func(s string) bool { return !slices.Contains(a, s) })
}

// covers reports whether a is at least as good as b in every respect we know.
func covers(a, b *Artifact, ignoreRecipe bool) bool {
	if a.Origin != "" && b.Origin != "" && a.Origin != b.Origin {
		return false // same name, different model
	}
	return a.bits > 0 && b.bits > 0 && a.bits >= b.bits &&
		a.Context >= b.Context &&
		superset(a.Capabilities, b.Capabilities) &&
		(ignoreRecipe || superset(a.Recipes, b.Recipes))
}

// compare describes what replacing a with the kept model b changes.
func compare(a, b *Artifact) string {
	var s []string
	if a.Quant == b.Quant {
		s = append(s, "same quant "+a.Quant)
	} else {
		s = append(s, a.Quant+" -> "+b.Quant)
	}
	if b.Context > a.Context && a.Context > 0 {
		s = append(s, fmt.Sprintf("context %dk -> %dk", a.Context/1024, b.Context/1024))
	}
	var gained []string
	for _, c := range b.Capabilities {
		if !slices.Contains(a.Capabilities, c) {
			gained = append(gained, c)
		}
	}
	if len(gained) > 0 {
		s = append(s, "adds "+strings.Join(gained, ", "))
	}
	if a.SizeGB > 0 && b.SizeGB > 0 {
		s = append(s, fmt.Sprintf("kept one is %.1f GB", b.SizeGB))
	}
	return strings.Join(s, "; ")
}

// analyze marks an artifact for deletion only when a kept artifact of the same
// family covers it. Anything that is better in some respect is kept.
func analyze(arts []*Artifact, ignoreRecipe bool) {
	// Within a family, an artifact always sorts after anything that covers it,
	// except for exact ties, where one of the two is kept.
	slices.SortFunc(arts, func(a, b *Artifact) int {
		prot := func(x *Artifact) int {
			if x.Protected {
				return 0
			}
			return 1
		}
		return cmp.Or(
			cmp.Compare(a.Family, b.Family),
			cmp.Compare(b.bits, a.bits),
			cmp.Compare(len(b.Capabilities), len(a.Capabilities)),
			cmp.Compare(b.Context, a.Context),
			cmp.Compare(len(b.Recipes), len(a.Recipes)),
			cmp.Compare(prot(a), prot(b)),
			cmp.Compare(a.SizeGB, b.SizeGB),
			cmp.Compare(a.IDs[0], b.IDs[0]),
		)
	})
	kept := map[string][]*Artifact{}
	for _, a := range arts {
		siblings := kept[a.Family]
		i := slices.IndexFunc(siblings, func(k *Artifact) bool { return covers(k, a, ignoreRecipe) })
		switch {
		case a.Protected:
		case i >= 0:
			a.Delete = true
			a.Why, a.Other = "covered-by", siblings[i].IDs[0]
			a.Comment = compare(a, siblings[i])
			continue
		case a.bits == 0:
			a.Why, a.Comment = "not-compared", "unknown quantization"
		case len(siblings) == 0:
			a.Why = "best-in-family"
		default:
			a.Why, a.Comment = "not-covered", "no kept sibling matches its quant, context, capabilities and engine"
		}
		kept[a.Family] = append(siblings, a)
	}
}
