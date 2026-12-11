# The kilogram fork of ds4

This fork (github.com/kilogram/ds4) carries Qwen3.8 on ROCm for AMD Strix
Halo (gfx1151), plus kilogram's own patches and features. Everything in
this directory is fork-only. Upstream has no `kilogram/` directory, so
these files do not conflict in a merge.

## Branches

```
upstream/main ........ main                 antirez/ds4, mirror only
kyuz0/main-gfx1151 ... kyuz0/main-gfx1151   the base, mirror only
                         └─ francosax/qwen38       six commits by francosax
                              └─ kilogram/patches    small patches and this tooling
                                   ├─ kilogram/<feature>
                                   └─ kilogram/<feature> ── kilogram/<feature>
```

1. `main` mirrors antirez/ds4. The fork does not build from it. Upstream
   has no Qwen3.8 on ROCm, and the base does not merge with it cleanly.
2. `kyuz0/main-gfx1151` mirrors kyuz0/ds4 at a commit we chose. It moves
   only when someone pushes a new commit to it on purpose.
3. `francosax/qwen38` holds francosax's Qwen and ROCm 10.1 commits,
   cherry-picked onto the base.
4. `kilogram/patches` holds patches too small for a branch of their own.
5. Each feature is a `kilogram/<feature>` branch. Start it from
   `kilogram/patches`. Start it from another feature only when it needs
   that feature's code.
6. A feature branch does not have to contain the newest
   `kilogram/patches`. The release merge brings them together. Rebase a
   branch only when the merge reports a conflict.
7. Two features that conflict become a chain: one starts from the other.

## Check

`kilogram/check` is the check entry point. It builds a source tree for
ROCm and runs `make test-rocm`, in buildkit. The tests need no GPU and no
model file.

```
export BUILDKIT_HOST=ssh://<build host>/run/user/<uid>/buildkit/buildkitd.sock
kilogram/check            # incremental: about 1 minute after the first run
kilogram/check --full     # the release build: about 4 minutes
```

The incremental build keeps objects in a buildkit cache mount and does not
force a rebuild. An object can be stale if a Makefile rule misses a
header. When a result looks wrong, run `--full`.

The check does not copy files that `.gitignore` names. Objects and
binaries from a local build stay out of the cache. Add each new build
product to `.gitignore`.

The check does not run on a GPU. It cannot find a wrong result or a slow
kernel. Those need a run on the hardware with a model.

## Release

`kilogram/release` makes a release candidate from the pushed branches.

```
origin/kilogram/* ─► leaves ─► merge each ─► full build ─► make test-rocm ─► tag
                                   │              │               │
                                   └──── failure ─┴───────────────┘
                                             │
                          push `integrate` + issue on kilogram/ds4
```

1. The script reads only branches on the fork, never local branches.
2. A leaf is a `kilogram/*` branch that no other `kilogram/*` branch
   contains. The script merges the leaves onto the base in name order.
3. The build is the full build. It does not use the object cache.
4. The tag is `kilogram-vYYYYMMDDHHMM` in UTC. It exists only after the
   build and the tests pass.
5. `integrate` exists as a branch only after a failure. It holds the last
   good merge. The script does not start while it exists.
6. With `DS4_IMAGE` set, the script also pushes the runtime image as
   `$DS4_IMAGE:<tag>`, before it pushes the tag.

A release candidate is not tested on a GPU. The smoke test with a model is
part of the rollout, outside this repository.

`kilogram/release --dry-run` merges, builds and tests, and changes
nothing. `--base REF` with `--dry-run` shows whether the branches survive
a new base.

## Merge only

`kilogram/merge` makes only the merge. It does not check out, build or
push. Use it to see whether a branch merges with the others before you
push it.

```
kilogram/merge                                    # result in `merged`
kilogram/merge --target merged-kvcache --local kilogram/kvcache
```

1. The script merges a fixed branch list, at the top of the script, onto
   the base. It makes one merge commit per branch, in list order. Keep
   the list equal to the leaves that `kilogram/release` merges.
2. It reads `origin/<branch>` for each branch in the list. `--local
   BRANCH` merges your local BRANCH in its place. A local BRANCH that is
   not in the list is merged last.
3. `--target BRANCH` names the local branch that gets the result. The
   default is `merged`. Give each parallel session its own target.
4. The target exists only after a run that succeeded. The script deletes
   it at the start of each run. It refuses a target that it did not make.
5. On a conflict the script exits 1. It prints the branch, the files, the
   last good merge and the commands that reproduce the conflict. With
   `git rerere` on (kg's git config has it), a conflict seen before comes
   back with the old resolution staged. Review it. Other errors exit 2.

## Moving the base

1. Try it: `kilogram/release --dry-run --base kyuz0/main-gfx1151` after a
   fetch of the `kyuz0` remote.
2. Rebase `francosax/qwen38`, then `kilogram/patches`, then each feature,
   onto the new commit. Check each one.
3. Push the new commit to the `kyuz0/main-gfx1151` branch on the fork.

## Toolchain

`kilogram/Containerfile` owns the toolchain: Fedora 44 and ROCm 10.0 for
gfx1151, with the base images pinned by digest. Its `runtime` stage is the
image. A deployment that needs more starts `FROM` that image.
