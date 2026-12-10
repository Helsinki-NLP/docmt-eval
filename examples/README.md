# Example: English→German, paragraph-level output

- `src.en`, `ref.de`: one sentence per line, documents separated by blank lines
- `hyp.de`: one paragraph per document (sentences merged and split on purpose)

```bash
docmt-eval -s hyp.de -r ref.de --src src.en -l de --align-only   # inspect alignment
docmt-eval -s hyp.de -r ref.de --src src.en -l de -m bleu chrf ter comet
# smaller/faster COMET model for a quick check:
docmt-eval -s hyp.de -r ref.de --src src.en -l de -m comet --comet-model Unbabel/eamt22-cometinho-da
```
