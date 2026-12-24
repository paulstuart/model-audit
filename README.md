# model-audit

Finds redundant models on a [Lemonade](https://lemonade-server.ai) server and writes a shell script of delete commands for you to review. It never deletes anything itself.

## Usage

```sh
go install github.com/paulstuart/model-audit@latest

export LEMONADE_API_KEY=...   # if your server requires one
model-audit                   # prints a summary, writes delete-obsolete.sh
$EDITOR delete-obsolete.sh    # remove anything you want to keep
./delete-obsolete.sh --yes    # refuses to run without --yes
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-base-url` | `http://localhost:13305` | Server to audit; the script deletes from the same host and port |
| `-out` | `delete-obsolete.sh` | Script to write |
| `-json` | | Also write every verdict, including the reason for keeping a model |
| `-ignore-recipe` | `false` | Let a model on one engine (recipe) replace one on another |
| `-ai` | | Ask this already loaded model for cross-family suggestions |
| `-cards` | `false` | Read model cards for lineage and purpose |
| `-hub-dir` | `/var/lib/lemonade/.cache/huggingface/hub` | Where to look for cards before fetching them |
| `-timeout` | `10m` | Overall time limit |

The generated script needs the `lemonade` CLI.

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

Registrations that use the same weights are kept or deleted together. Lemonade keeps a file while another downloaded model needs it, so deleting only one of them frees no space. The summary lists them as `shared`.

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
