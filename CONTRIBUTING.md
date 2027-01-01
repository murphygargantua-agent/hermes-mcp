# Contributing to hermes-mcp

Thanks for considering a contribution. This project is small on purpose — a focused bridge from Claude to Hermes Agent. Patches that keep it small are very welcome.

## Quick start

```bash
git clone https://github.com/mlennie/hermes-mcp.git
cd hermes-mcp
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run the test + lint suite the same way CI does
ruff check .
ruff format --check .
mypy src/
pytest
```

## How to propose changes (GitFlow)

1. Open an issue first for anything beyond a typo or doc fix. Especially before adding new MCP tools or new dependencies — the project deliberately keeps its surface tiny.
2. Branch off **`develop`** — `feature/<summary>` for new work, `fix/<summary>` for bug fixes — make focused commits, add tests for new behavior.
3. Open a PR **against `develop`**. CI runs on **every branch** (any push + any PR) and must pass before review.
4. Keep `CHANGELOG.md` updated under the `Unreleased` section.
5. Releases happen when `develop` is merged into `main` (see [Release process](#release-process)); never open PRs against `main` directly.

### Commit messages: Conventional Commits

Releases are **computed from commit messages** on `main`, so PR titles/commits must follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add hermes_schedule_cron tool      → minor release
fix: refresh-token race on /token        → patch release
docs: clarify tunnel setup               → no release
refactor/test/ci/chore: ...              → no release
feat!: drop bearer-token path            → major (or use BREAKING CHANGE footer)
```

Format: `type: summary` where type is one of `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `ci`, `build`, `chore`, `revert`. A `BREAKING CHANGE:` footer (or `!` after the type) forces a major bump.

## Things we welcome

- Bug fixes with regression tests.
- Documentation improvements — especially screenshots of the Claude Desktop / mobile connector setup.
- Hardening: extra tests around the OAuth provider, the gateway HTTP client, timeouts, log redaction.
- Improvements to the doctor self-checks.
- Translations / i18n of the README (in a `docs/i18n/` subdir).

## Things we are cautious about

- **New MCP tools.** The plan is to start with `hermes_ask` only and only add specialized tools (`hermes_schedule_cron`, etc.) when there's a clear, repeated friction in real-world use.
- **New dependencies.** Each one is supply-chain surface. Justify in the PR description.
- **Telemetry / analytics.** No, by policy. Don't propose this.
- **Authentication changes.** OAuth 2.1 is the auth model. Changes that touch `oauth.py`, `RequireAuthMiddleware` wiring, or the exact redirect-URI allowlist need a strong rationale and tests covering the security invariants.

## Code style

- `ruff` for lint + format. Just run `ruff format` before committing.
- `mypy --strict` clean.
- Short docstrings. Explain *why*, not *what* — the code says what.

## Reporting security issues

See [SECURITY.md](SECURITY.md). Do not open public issues for vulnerabilities.

## Release process

Fully automated — **no manual version bumps and no hand-made tags.**

1. Merge `develop` into `main`. semantic-release publishes **stable**
   releases from `main` and **pre-releases** from `alpha` — the only two
   release branches (the tool's defaults also cover `master`, `next`,
   `next-major`, `beta` and maintenance branches, which this repo does not
   use).
2. CI's `release` job (`.github/workflows/ci.yml`, push to `main` or
   `alpha` only) runs
   [semantic-release](https://semantic-release.gitbook.io/), which:
   - analyzes Conventional Commit messages since the last tag and computes the
     next version (`fix:` → patch, `feat:` → minor, `BREAKING CHANGE` → major;
     `docs:`/`chore:`/etc. → no release);
   - runs `scripts/sync-version.py` to write that version into `pyproject.toml`
     (the single source of truth for the package version);
   - commits `pyproject.toml` as `chore(release): X.Y.Z [skip ci]`, tags it
     `vX.Y.Z`, pushes both, and creates the GitHub Release with generated notes.
3. The `v*` tag push triggers `.github/workflows/release.yml`: build the
   wheel/sdist, verify tag == `pyproject.toml`, create the GitHub Release from
   the matching `CHANGELOG.md` section, and — **only on the upstream
   `mlennie/hermes-mcp` repository**, which owns the PyPI project — publish to
   PyPI via trusted publishing. Forks skip the PyPI job by design.

Local dry-run (optional): `npm ci && npx semantic-release --dry-run`.
