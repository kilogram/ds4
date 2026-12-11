# ds4, kilogram fork

- Read `kilogram/README.md` first. It holds the branch layout and the
  release rules. Read this file and the README from
  `origin/kilogram/patches` (`git show origin/kilogram/patches:CLAUDE.md`
  after a fetch): a feature branch can carry an older copy.
- Run the `kilogram/*` scripts under `direnv exec ~/src/ds4`, for example
  `direnv exec ~/src/ds4 kilogram/check`. `~/src/ds4/.envrc` sets
  `BUILDKIT_HOST`, `DS4_IMAGE`, `DS4_REGISTRY_INSECURE` and
  `DS4_RELEASE_FILE`, and a non-interactive shell does not load it.
- The check entry point is `kilogram/check`. It must pass before a change
  is done. It needs `BUILDKIT_HOST`. It does not run on a GPU.
- Before you push a `kilogram/*` branch, see whether it merges with the
  others: `kilogram/merge --target <your-session> --local <branch>`
  ("Merge only" in `kilogram/README.md`).
- On a merge conflict, follow "On a conflict" in `kilogram/README.md`.
- Run `kilogram/release` in a worktree at `origin/kilogram/patches`: it
  runs the `kilogram/merge` beside it. Run `--dry-run` first. A release
  writes its tag to `DS4_RELEASE_FILE`. Then, in `~/src/infra`, run
  `just plan andes` (see `~/src/infra/CLAUDE.md`) and show kg the plan.
  kg runs `just apply andes`.
- `origin` is kilogram/ds4. Never push to `upstream`, `kyuz0` or
  `francosax`, and name `--repo kilogram/ds4` in every `gh` command that
  writes: inside a fork, `gh` picks the parent repository by default.
