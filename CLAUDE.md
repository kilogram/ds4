# ds4, kilogram fork

- Read `kilogram/README.md` first. It holds the branch layout and the
  release rules.
- The check entry point is `kilogram/check`. It must pass before a change
  is done. It needs `BUILDKIT_HOST`. It does not run on a GPU.
- Before you push a `kilogram/*` branch, see whether it merges with the
  others: `kilogram/merge --target <your-session> --local <branch>`
  ("Merge only" in `kilogram/README.md`).
- On a merge conflict, follow "On a conflict" in `kilogram/README.md`.
- `origin` is kilogram/ds4. Never push to `upstream`, `kyuz0` or
  `francosax`, and name `--repo kilogram/ds4` in every `gh` command that
  writes: inside a fork, `gh` picks the parent repository by default.
