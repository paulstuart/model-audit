# model-audit

Finds redundant models on a [Lemonade](https://lemonade-server.ai) server and lists them, or writes a shell script of delete commands for you to review. It never deletes anything itself.

## Safety

`model-audit` has no code that deletes models. It reads the model list and what's loaded from Lemonade, and prints or writes the results. Models are only deleted if you run the generated script yourself, with `--yes`.

It writes only the files you name with `-out` and `-json`, replacing any that exist, and a cache of model cards if you use `-cards`. With `-ai`, it also sends a chat request to a model that's already loaded.

## Usage

```sh
go install github.com/paulstuart/model-audit@latest

export LEMONADE_API_KEY=...   # if your server requires one
model-audit                   # print a table
model-audit -out cleanup.sh   # write the delete script
$EDITOR cleanup.sh            # remove anything you want to keep
./cleanup.sh --yes            # refuses to run without --yes
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-base-url` | `http://localhost:13305` | Server to audit; the script deletes from the same host and port |
| `-out` | | Write the delete script to this file instead of printing a table |
| `-json` | | Write every verdict to this file instead of printing a table |
| `-all` | `false` | Include every kept model in the table |
| `-ignore-recipe` | `false` | Let a model on one engine (recipe) replace one on another |
| `-ai` | | Ask this already loaded model for cross-family suggestions |
| `-cards` | `false` | Read model cards for lineage and purpose |
| `-hub-dir` | `/var/lib/lemonade/.cache/huggingface/hub` | Where to look for cards before fetching them |
| `-timeout` | `10m` | Overall time limit |

The generated script needs the `lemonade` CLI. Before each deletion it checks what is loaded: it skips models in use, and stops if it can't get the server's status.

### Output

Results go to stdout and commentary, such as totals and warnings, goes to stderr. Use `-` as the file name to send the script or JSON to stdout:

```sh
model-audit 2>/dev/null | awk '$1 == "delete" { print $3 }'
model-audit -json - | jq -r '.[] | select(.delete) | .ids[]'
```

The table has one row per registration:

| Column | Content |
| --- | --- |
| `ACTION` | `delete`, `suggest` (from the AI pass) or `keep` |
| `GB` | Size, or `-` if unknown or already counted on the row above |
| `MODEL` | Name to use with `lemonade` |
| `WHY` | One word, such as `covered-by`, `same-weights`, `based-on` or `loaded` |
| `OTHER` | The model that `WHY` refers to |
| `COMMENT` | What a replacement changes, a card's description, or a problem reading the card |

Only `COMMENT` contains spaces, so the other columns can be split on whitespace. On a terminal, lines are cut to fit, and a narrow one shows each comment below its row. Piped output is always complete, with one line per row.

## How it decides

Models are grouped into families by checkpoint name, ignoring quantization and packaging. Fine-tunes are separate families. A model is marked for deletion only if one kept model in its family is at least as good in every respect:

- quantization (bits per weight)
- context window
- capabilities, such as vision, tool calling or MTP
- engine, unless `-ignore-recipe` is set

Quality wins over size, so a Q8 replaces a Q6 even though the Q6 is smaller and faster. Remove the line from the script if you prefer the smaller one.

These are never marked:

- loaded models and members of collections
- models with an unrecognized quantization
- cloud models and files in an extra models directory, which are left out of the audit

Registrations that use the same weights are kept or deleted together. Lemonade keeps a file while another downloaded model needs it, so deleting only one of them frees no space. The table marks them `same-weights`.

Sizes come from the server and are upper bounds: auxiliary files such as a vision projector may be shared with a model you keep.

## Model cards

With `-cards`, the audit reads each model's README. It looks in Lemonade's hub cache first, then fetches the card from Hugging Face and caches it for 30 days in your user cache directory. Fetching tells Hugging Face which repositories you look up, so this is off by default. No token is sent, so cards of gated models may be unavailable.

Cards are used in three ways:

- The `base_model` links are followed to the original. Two models with the same name but different origins are no longer compared.
- Kept models that someone else built on a differently named base are listed with that base and the first paragraph of their card. These are mostly fine-tunes and merged adapters, but also some conversions for other engines.
- The AI pass gets the base model and a short card excerpt for those same models.

Cards can prevent a deletion but never cause one through the rules above. Differently named models stay separate even if a card calls one a quantization of the other, because those tags are often wrong. Descriptions are the authors' own claims.

## AI pass

The rules above only compare variants of one model. With `-ai MODEL`, a loaded model is also asked which kept models are superseded by another family, such as a newer generation. Its answers are constrained:

- both the model and its replacement must be in the local inventory
- loaded models and collection members can't be flagged
- the replacement must itself be kept
- suggestions are commented out in the script, so each one needs a deliberate opt-in

It does not look for newer models that you haven't downloaded.

## Development

```sh
go vet ./... && go test ./...
```

Checked against Lemonade 2026.52.0.
