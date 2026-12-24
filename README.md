# model-audit
Audit lemonade server for no longer useful models

AI-assist design & guardrails
The deterministic core answers “is there a better variant of this family among what I have?” — which is most of the value. The AI pass answers the harder questions: “does a better generation exist in the registry” (e.g., is there a DaisyRose-2 or Gemma-5 that supersedes your singletons) and cross-family obsolescence. Guardrails: (1) only models present in the fetched inventory can be flagged, (2) loaded models are unconditionally protected regardless of what the AI says, (3) output is still review-only.

Once you’ve reviewed the generated script, I can run the deletions for you via the server’s delete_model — just paste back the list you approve and I’ll process them one by one.
