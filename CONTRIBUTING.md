# Contributing

Thanks for your interest!

This is a small research-style prototype, so contributions are kept lightweight:
- Bug fixes
- Improvements to determinism/reproducibility
- Small readability refactors
- Documentation improvements
- Additional unit tests (fast + deterministic)

## Local checks

```bash
cargo fmt
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-targets --all-features
```

## Style

- Keep modules small and cohesive.
- Prefer explicit types and small helper structs over long argument lists.
- No unsafe.
- Keep dependencies minimal.

## Pull requests

- One logical change per PR.
- Include a short description and why it helps.
- If behavior changes, include a note in the README or add/update a test.
