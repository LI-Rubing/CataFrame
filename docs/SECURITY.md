# Security and release checklist

- Keep datasets, annotations, model weights, feature caches, predictions, logs, and raw responses outside this repository.
- Provide all local paths through `config.example.json` or environment variables.
- Do not commit credentials, cookies, SSH keys, API tokens, internal hostnames, or user-specific paths.
- Selection and inference code must not read ground truth.
- The evaluator is post-hoc only and must not influence selection.
- Before publishing, run a repository scan for secrets and absolute paths.
