# KV chunk store: incremental disk checkpoints

Status: design, revision 2 (2026-11-29). Not implemented.
Revision 1 had an architect review: approve with changes. This revision
applies those changes and the owner's scope decisions. It is not
reviewed again.

## Problem

A disk KV checkpoint is one file with the full session state. Each save
of a growing conversation writes the whole conversation again.

- A conversation of N tokens, saved every D tokens, writes about
  31 KiB × N² ÷ 2D.
- Measured over 24 hours (several agents on one slot, Qwen3.8, 262K
  context): 789 requests, 344 saves, 393 GiB written.
- A 160K-token checkpoint is 5.3 GiB.
- Each save also stages the full payload in `/tmp` and copies it.
- The eviction score deletes the newest save first when the store is
  full: 283 of 319 deleted files were never read.

Goal: a save writes only the state that is new since the last save, and
a new save is never the first to be deleted.

## Facts about the state (Qwen3.8 Flash Next)

| Part | Size | Behaviour |
|---|---|---|
| Rows: attention KV, indexer keys, block keys, positions | 31.5 KB per token | Append-only. Old rows never change. |
| Head: GDN state and conv history of 36 linear layers, PLE history, n-gram context, mrope delta, logits | 113.5 MiB, fixed | Each token changes it. Valid at one position only. |

1. Rows `0..n` are valid for every prefix of the conversation.
2. A session can resume only at a position that has a head.
3. A head can be captured only when the graph is at that position. Rows
   can be saved for any position at or below the graph position.
4. Replay of stored tokens from a head rebuilds the later state as
   closely as a second prefill with another chunk schedule does. The
   tokens are exact, and nothing is sampled again.

GPU tests 5 to 7 checked facts 1 and 4 on 2026-11-30 (see "Tests").
Fact 1 holds exactly. Fact 4 holds only as closely as two prefill
schedules agree, and that is not bit-equal.

## How lookup works today

- The key of a checkpoint is the SHA-1 of a text. Normally it is the
  rendered tokens. After a reply with hidden reasoning it is the visible
  transcript that the client will send back.
- A request is rendered to text. The longest checkpoint whose text is a
  byte prefix of the request wins. Tokens are not compared.
- The load restores the stored tokens, hidden ones included. Only the
  text after the key is tokenized.

This design keeps that behaviour. For `/v1/messages` the key is the
rendered tokens, because the client replays its reasoning. A trace of
the measured day shows that every surviving save was found.

## Concepts

- **Checkpoint**: a position in a token chain. It always has a token
  hash. It can have a text key and a head.
- **Token hash**: `H_n = SHA256(H_n-1, token ids of the interval)`. It is
  the identity of a checkpoint. The root value is the engine's state
  identity: model, quant bits, payload ABI and steering settings.
- **Chunk**: the rows and token ids between two consecutive checkpoints.
  One immutable file, named by the token hash of its end.
- **Head**: the fixed state at a checkpoint. A separate immutable file
  with the same hash.
- **Text key**: text length and text hash. A checkpoint has one only
  where ds4 knows the text that the client will send back: at a cut in a
  prefill and at a turn end.
- **Chain**: a chunk and all its ancestors, by parent hash.
- **Cursor**: the engine's row position. The store keeps it as an opaque
  value.

```
            chunk A        chunk B         chunk C        chunk D
tokens   [ S  V0  V1 ]  [ t0 t1 t2 V2 ]  [ t3  V3a ]    [ V3b ]
parent       -              A               B              C
text key  "S V0 V1"     "S V0 V1 V2"      none        "S V0 V1 V2 V3"
head        disk           none            none          disk
            (S, V = visible text; t = hidden reasoning)
```

## Rules

1. A chunk file and a head file are written one time and never changed.
2. A chunk names its parent by token hash. Its start position equals its
   parent's end position. A load uses a chunk only if its chain is
   complete.
3. A lookup matches text keys only. A chunk without a text key is
   reached through a parent link.
4. Chunks from two token paths are never joined, even when their visible
   text is equal.
5. Two checkpoints can have the same text key. Both are valid matches.
6. A parent's last-use time is never older than its child's.
7. Deletion of a head never makes a chain invalid.
8. Any subset of the files on disk is a valid store.
9. One server uses one KV directory. The store does not check this.

Where each rule is enforced:

- **Rule 4**: the store derives the chain from the session's tokens. It
  keeps the token list that it has hashed. At each save it takes the
  common prefix with the live tokens, drops chain entries past that
  prefix and continues from the last one left. No server path maintains
  the chain. A chain test drives every reuse tier, a rewind, a cancel
  and a failed write.
- **Rule 6**: one clock value for each save or load, rounded to a
  minute. Every touched file and every new file gets that value with
  `utimensat`. The order is root to leaf, and the new file comes last.
  A file whose mtime is already at that value is skipped. A property
  test runs random saves, loads, reclaims, crashes and clock jumps.
- **Rules 1 and 2**: the store adds a chunk to the chain only after its
  rename succeeds. A failed write makes the next chunk longer. It never
  leaves a missing parent.

## Files

All files are in the KV directory. A write goes to a temp file, in
order, with no preallocation. Then it is renamed. Writes are
synchronous, under the inference lock, with no `fsync`. There is no
staging file: the engine gives the size of a row range before the write.

- **Chunk** `<token hash>.kvc`
  - Fixed header: magic, version, payload ABI, start and end position,
    start and end cursor, parent hash, text key (optional), payload
    length.
  - Then: token ids of the interval, the rows.
  - A chunk with a text key also holds the tool-call map for its whole
    prefix. The map is frozen at write time.
- **Head** `<token hash>.kvh`: header, cursor, payload length, the fixed
  state.
- There is no policy file. The last-use time is the file's mtime.
- Nothing is rewritten in place. Today the store rewrites the header
  for hit counts and rewrites the tool-map trailer. Both go away.

Format version: the header starts with the magic and one version byte.
Every format change raises it. A reader ignores a file of another
version, but still counts it in the space budget, so it ages out. Old
`.kv` files are ignored and never deleted, because ds4-agent writes its
own session files in that format.

Same position: a save at the position of the chain's last checkpoint is
that checkpoint. It only adds a head file. A save of a hash that exists
is a touch.

## Life of a request

1. Render the request to text. A hit on the live session uses no store.
2. On a miss, save the outgoing session: rows since its last checkpoint,
   and its head.
3. Make one hash pass over the request text. Emit a digest at each text
   length that the store knows. Look up each digest in the text map.
4. Choose the match with the least work: tokens to prefill after the
   match, plus tokens to replay from the nearest head at or before it.
   Skip a match with a broken chain.
5. Open every file of the chain. Then load rows `0..h` and the head at
   `h`. If the live rows already share the prefix to `h`, load the head
   only.
6. The token list is the token ids of the chain. Prefill the stored
   tokens from `h` to the match, then the tokenized rest of the text.
7. Restore the tool-call map from the matched chunk.
8. If a file fails, try the next match. Without one, prefill from text.
9. Touch the chain (rule 6).

## When checkpoints are taken

| Trigger | Rows | Text key | Head on disk |
|---|---|---|---|
| End of the system prompt | yes | yes | always |
| Every K tokens in a prefill (default 10,000) | yes | yes | by the T rule |
| Turn end | yes | yes | by the T rule |
| Eviction from the GPU, shutdown | yes | as known | always |

- A sync call splits its tokens into prefill chunks (8,192 by default),
  counted from the start of that call. A cut on such a boundary changes
  nothing: test 7 gave byte-equal state. So a K cut is placed on the
  next chunk boundary of the running sync, not at a fixed position.
- A cut at any other position changes the later state as much as
  another chunk schedule does. The system prompt end is such a cut.
  Today's cold checkpoint has the same effect (issue 1359).
- The text key of a cut in a prefill is the matched key text plus the
  rendered tokens after it, up to the cut.
- The turn-end save runs after the server has recorded the tool ids and
  the visible text of the turn.
- If the graph cannot give a head (after a rewind with no snapshot), the
  checkpoint has none. If the rows also fail, the chain does not
  advance.
- There is no cut inside a decode. The turn end covers it.
- System prompts are not pinned. Rule 6 makes them the last to go.

## Head policy

A head equals 3,700 tokens of rows. A head on every reply would write
about 85 GiB a day at 789 requests.

- **T rule**: write a head if the rows since the last disk head on the
  chain are at least as large as a head. T is the head size divided by
  the row bytes per token. The engine gives both numbers.
- Eviction, shutdown and the system prompt end write a head always.
- Heads have their own space budget and their own LRU. Any policy is
  safe for heads (rule 7).

Effects:

- A resume after a slot swap needs no replay.
- A resume after a crash replays at most T tokens.
- A fork to an earlier turn replays at most T tokens.

## Index

One scan at start gives all in-memory state: `readdir`, open, `fstat`,
read of the fixed header. Today the store scans on every lookup.

- **Index**: token hash → parent, positions, file, has-head, size.
- **Text map**: (text length, text hash) → token hashes.
- **LRU order**: from mtime.

A 512 GiB store holds some thousands of files.

## Space reclaim

- Order: oldest mtime first. On a tie, the largest end position first.
- Each entry is treated alone. The reclaim does not walk chains.
- A chunk on the chain of a live slot is never deleted.
- Deletion of a chunk also deletes its head.
- A stranded chunk is unreachable and ages out.
- **Safe policies**: a score that only rises with last-use time and
  hits, and only falls with position. LRU, LFU and decayed hits are
  safe. Scores with a size term, FIFO and random are not safe.
- The first version is LRU. There are no hit counts.

## Durability

| Lost or damaged | Effect |
|---|---|
| Chunk | Its descendants are unreachable. The conversation resumes from the nearest intact ancestor that has a text key, and prefills the rest from text. Hidden reasoning after that point is gone. |
| Head | A longer replay from the previous head. With no head, replay from stored tokens. |
| mtimes | One poor reclaim round. |
| Process memory | The scan rebuilds the index and the text map. |

- The scan drops a file that is shorter than its header says. This
  detects a write that a power loss cut short.
- Temp files are deleted at start.
- No transaction is needed (rules 1, 2 and 8).
- Bit rot is left to the filesystem. No checksum.

## Engine changes

- Save and load of a row range between two cursors, with its size known
  before the write.
- Save and load of the head alone.
- Three values for the store: the state identity, the head size and the
  row bytes per token.
- A full payload equals the chunks joined plus the head. A round-trip
  test enforces this.
- SHA-256 is already in the tree (`ds4_image.c`). It moves to a shared
  place. No library is added: ds4 links only the math, thread and GPU
  libraries.

## Model families

The store has no knowledge of a family. All family code is in the
engine's two save and load pairs.

| Family | Rows per token | Head | In the head |
|---|---|---|---|
| Qwen3.8 | 31.5 KB | 113.5 MiB | GDN state, conv history, PLE history, n-gram context, mrope delta, logits |
| DeepSeek V4 Flash / Pro | 13.8 / 19.7 KB | 23 / 34 MiB | Raw KV ring (last 128 rows), compressor and index state, logits |
| DeepSeek V4.1 Flash | 6.4 KB | 10.5 MiB | 128-slot window ring, previous KV when the position is odd, logits |
| GLM 5.2 | 190 KB | 0.6 MB | Logits only. Every position can resume. |
| GLM 5.3 Flash | 23.9 KB | 146 MiB | KDA conv and recurrent state, indexer partial pool, logits |

- The split holds for every family: rows are append-only, and all state
  of a partial unit (a ring, a partial pool, a compressor) is bounded
  and goes in the head. For GLM and DeepSeek this comes from comments
  and layout, not from every write path.
- A cursor is not a token position. DeepSeek stores one compressed row
  for 2 or 4 tokens. Qwen pools block keys by 4 tokens.
- **First version: Qwen.** A family without the split writes one chunk
  for `0..n` with no parent. That is today's behaviour in the new
  format.
- Each further family is one engine change of a few hundred lines, plus
  GPU tests 5 to 7 for that family. None is planned now.
- No family shifts the context or rewrites old rows. A full context is
  an error. ds4-agent compacts by a new transcript, which is a new
  chain.
- Qwen MTP predictor rows are not stored. They affect draft quality
  only. A load clears them, and new decode steps fill them again. To
  store them later is a version change.
- Vision sessions stay excluded, as today.
- Distributed and tensor-parallel modes use the one-chunk form. Neither
  runs Qwen.

## Estimate for the measured day

| | Today | This design |
|---|---|---|
| Rows | 393 GiB (full state on each save) | 16 to 99 GiB |
| Heads at eviction (256) | in the above | about 29 GiB |
| Heads by the T rule | in the above | at most the row figure |
| Total | 393 GiB | 60 to 230 GiB |

- The low row figure counts the 0.53 M generated tokens only. The high
  figure counts all 2.83 M prefilled tokens as new.
- Much of that prefill followed a deleted save. Rule 6 removes those
  deletions, so the result should be near the low end.
- A row is written again after a fork or a rewind, for the part since
  the last common checkpoint.

## Tests

Done:

1. Resume-miss trace: the saves were correct. The store deleted them.
2. Key stability for `/v1/messages`: the key is a byte prefix of the
   next request when the client replays its reasoning.
3. Write estimate: the table above.
4. Baseline: a CPU-only build of `ds4_test --server` passes. The real
   entry point, `make test-rocm`, is not run yet.

GPU run of 2026-11-30 (`tests/test_qwen_state_split.c`, Qwen3.8 Q4 on
ROCm, 32K context, branch commit a5115cb):

5. **Rows are append-only: pass.** Save at 6,002 tokens, decode 600
   tokens with 565 verify cycles and 532 rejected drafts, save again.
   All 50 row regions are byte-equal.
6. **Head plus replay: close, not equal.** Load the save at 6,002,
   prefill the same 600 tokens, compare with the decoded state. No
   tensor is byte-equal. Logits differ by 0.12 on average and 1.18 at
   most. The argmax is the same, and 64 greedy tokens are identical.
7. **Prefill boundaries.**
   - A cut on a chunk boundary of the sync, with a save there:
     byte-equal in every region.
   - Cuts at 4,001 and 9,002, against one sync with a boundary at
     8,192: no tensor is byte-equal. Logits differ by 0.27 on average
     and 1.9 at most. The argmax is the same, and 64 greedy tokens are
     identical.

What this means:

- The difference in test 6 is of the same size as the difference in
  test 7. A replay from a head is as good as any second prefill, which
  is what a resume from an older checkpoint does today.
- The engine's state depends on the chunk schedule, with or without
  this design.
- A save of a hash that exists keeps the first rows. A later run that
  computed the same tokens with another schedule then continues on rows
  that differ by this amount. The design accepts this.
- Speed on this run: prefill 550 tokens/s at 6K to 12K, replay of 600
  tokens in 1.6 s. A replay of T = 3,700 tokens is about 7 to 10 s.

Round trip of the split (RT), run on 2026-11-30 at fba6a84: pass.

- Rows 0..4,001, 4,001..6,303 and 6,303..6,602 plus the head at 6,602,
  loaded into a new session, give a full payload byte-equal to a direct
  save outside the MTP block. This held after 279 verify cycles.
- Rows 0..4,001 saved at 4,001 and at 6,602 are byte-equal.
- 64 greedy tokens from the loaded session and from the saved one are
  identical.
- A load of rows 0..4,001 with the head at 4,001, then a replay of
  2,601 tokens, is close and not equal: logits differ by 0.056 on
  average and 0.43 at most, and the argmax is the same. This matches
  tests 6 and 7.
- Every bad load was refused: no begin, a short or cut blob, other
  rows, rows out of order, a wrong token count, a head of another
  position.
- Speed: the split load of 6,602 rows takes less than 0.1 s from the
  page cache. The replay of 2,601 tokens takes 5.5 s.
- Sizes: 30.0 KiB of rows per token (120.2 MiB for 4,001 rows). The
  head is 113.5 MiB.

Part of the build (no GPU):

8. Property test of reclaim (rule 6).
9. Chain test over every path that changes the session (rule 4).

## Deferred

Each item was designed and then cut from the first version.

- **Head ring in memory.** The last N heads of the live session, or
  heads across conversations, so a fork or a swap needs no disk head.
  First measure how often a request returns to a point behind the last
  checkpoint.
- **Background row writer.** Rows staged out of the GPU and written
  during the client's round trip. A rewind can overwrite rows while the
  writer reads them, so the copy to host memory must finish under the
  inference lock.
- **A threshold for eviction heads.** Skip the head if the last disk
  head is near. It trades writes for a few seconds of replay.
- **Distributed mode.** One wire change: the snapshot save request gets
  a row range, a flags word (send rows, send head) and a ring slot
  number, with ring capture, restore and drop reserved. A request of the
  old size means "all rows, with head". An old worker rejects the longer
  request with a clean error and keeps the connection. It closes the
  connection on a new frame type, so none is added. The load is
  unchanged: the coordinator joins the chain into one payload.
- **Tensor-parallel mode.** V4.1 on ROCm streams one seekable payload to
  the worker, so the store would give it the chain joined.
- **Direct parallel reads** from disk into the row tensors.
- **Compression of rows** (upstream PR 186).
- **Hit-based reclaim.** It needs hit counts that survive a restart.

## Rejected alternatives

- Tune the save flags or skip small evictions: lowers the count, keeps
  the N² cost.
- RAM tier, NFS or a second disk: moves the writes, does not remove them.
- A second live slot: disables MTP on ROCm.
- One file per conversation, extended in place: loses older resume
  points.
- One file with many heads, copied on a branch: a full write per branch.
- A tree with child counts: the touch rule gives the same safety.
- A trie index: the lookup is one hash pass with a flat map.
- Cuts only at turn ends: no cut inside a long prefill.
- A disk head on every reply: about 85 GiB a day.
- A policy log file: mtime is enough for LRU.
- Pinned system prompts: prompts change, and rule 6 protects them.
- Text keys alone as identity: breaks rule 4.
- A random id per chunk: correct, but two saves of one path would not
  share files.
- Text keys at the end of thinking or between tool calls: no new bytes
  in the key, or the text is not known at that time.
- Chunk stores on workers: files would depend on the layer route.
- Feature flags in the format: one version byte is enough.
- A lock on the KV directory: one server per directory is assumed.
- Payload checksums and `fsync`: left to the filesystem.
- SHA-1 for the hashes: the store trusts the hash alone, and clients
  supply the text.

## Upstream discussion

No maintainer comment exists on any of these threads.

- Issue 444, comment of 2026-06-23: proposes a "tree of chunks" with
  parent hashes and leaf-only eviction, and names the O(n²) disk cost.
- Issues 1186, 1368, 1266, 444: the flat store evicts the checkpoint
  that the next request needs. One report measured 332 GiB in 85 hours
  with 98% of files unread.
- Issue 209: the maintainer sees the disk store and the page cache as
  the answer to multi-session use.
- Issue 1359: a checkpoint that adds a prefill boundary changes greedy
  output.
- About 19 pull requests on the store are open. The eviction and
  timing ones patch problems that this design removes.

## Open points

1. Is the test 6 and 7 difference acceptable for sampled output? Only
   the argmax and a greedy continuation were compared.
2. Names: "checkpoint" also means the session's token list in the
   engine, and "head" also means an attention head.
3. The size of the tool-call map for a long prefix.
4. The MTP predictor's rows for prefilled spans can hold old content
   today, because a reset does not clear the tensors. The split load
   zeroes them (phase 1). The full load and a plain sync still do not.

## Phases

The branch is `kilogram/kvcache`, on `kilogram/patches`. The metrics
patch (`kilogram/metrics`) goes on top of it: the store keeps
`ds4_kvstore_set_metrics_fn` and the metric names.

0. A test driver for tests 5 to 7. It uses only the session API of
   today, so the tests can run before any engine change.
1. Engine, Qwen: save and load of a row range and of a head, with the
   round-trip test.
2. Store: a policy core with no IO (index, chain from tokens, lookup
   choice, reclaim choice) with tests 8 and 9. Then files, scan, chain
   load and all head triggers.

Other families come later, one engine change each.

## Phase 1: the engine split for Qwen

Decisions:

1. Two blob kinds, each with its own fixed header of u32 fields: magic,
   version 1, the family tag, then the five shape fields that the
   payload load checks (embd × hc, layers, head dim, indexer head dim,
   vocab).
   - Rows (`DSVR`): then `from`, `to`. Body: per attention layer except
     the MTP layer, K, V and indexer rows `[from, to)` and block keys
     `[from/4, to/4)`. Then position rows `[from, to)`.
   - Head (`DSVH`): then `pos`. Body: logits, the GDN state and conv
     history of each linear layer, PLE history, n-gram context, mrope
     delta. No token ids: the caller passes them to the load.
2. Sizes are arithmetic on the shape (`qwen4_rows_blob_bytes`,
   `qwen4_head_blob_bytes`). A load accepts only the exact size.
3. A save of rows needs `from <= to <= position`. A save of the head is
   at the position only. Both refuse what the full save refuses, and a
   session with vision state.
4. The load runs begin, then row ranges contiguous from 0, then the
   head. Begin resets the graph and zeroes the MTP layer's K, V,
   indexer and block-key tensors. Any failure resets the graph and
   invalidates the session.
5. MTP rows are zeroed, not proved unread: the predictor at `idx`
   attends MTP rows `[0, idx + T)` whatever `mtp_pos` says.
6. The state identity is SHA-256 over the format versions, the model
   variant, the routed quant bits, the GGUF header bytes, the rope
   table (YaRN changes K), and the steering scales and vectors.
7. SHA-256 moves to `ds4_sha256.h`, header-only, so no link line
   changes.
8. The full payload path is not changed. Both paths share the size and
   tensor span helpers.

```
begin ──► rows [0,a) ──► rows [a,b) ──► ... ──► head(n, tokens 0..n) ──► valid at n
  │            │               │                       │
  └────────────┴── any error ──┴───────────────────────┴──► reset + invalidated
```

## Status

Done:

- Phase 0 (7035928): `tests/test_qwen_state_split.c` runs tests 5 to 7.
  The GPU run of 2026-11-30 is under "Tests".
- Phase 1, engine (6b7177b, 0fc9a5a): SHA-256 in `ds4_sha256.h`, and
  the row and head split in `ds4.c` with its API in `ds4.h`.
- Phase 1, tests (76da5b4): the driver's RT test and `--only`. Its
  self-check covers sizes, block ranges, headers and SHA-256 without a
  GPU. `make test-rocm` now runs that self-check.
- `kilogram/check --full` passes on 76da5b4. The CPU build and the
  self-check pass on each commit. The GPU build of the driver is
  compiled by the check.
- RT passed on the GPU on 2026-11-30 at fba6a84. See "Tests".

- Phase 2, policy core (d7d2f23, 8c773eb, 1ea5118): `ds4_kvchunk.c/.h`
  hold the index, the live chains and every decision, with no IO. Its
  header lists the invariants. `tests/test_kvchunk_core.c` holds tests
  8 and 9, and `make test-rocm` runs it. 18 of 19 code mutations make
  it fail, and the last one changes no behaviour.
- Phase 2, file layer (fd998ce, a06d288): `ds4_kvchunk_store.c/.h`
  scan, save, load, touch and reclaim on disk. The header holds the
  layout and the guarantees S1-S8. `tests/test_kvchunk_store.c` uses a
  fake engine, and `make test-rocm` runs it. All 16 store mutations
  make it fail. `kilogram/check` passes.
- Phase 2, S5 fix (aaf1c0e): a file that cannot be opened is skipped,
  not deleted.
- Phase 2, server wiring (8bc5f7e): `--kv-chunk-store` in
  `ds4_server.c`, off by default. CPU tests in `ds4_test --server` cover
  the flag, the store choice, the cut text key and the live anchor. 4
  of 5 code mutations made them fail. One more assertion catches the
  fifth.
- GPU e2e script (e11063b): `tests/kvchunk_server_e2e.sh`, six
  scenarios. `kilogram/check` passes on e11063b.
- First GPU e2e run, at bb434f0: scenarios 2 to 5 passed. Scenario 1
  found no system-end save (see "Found in the server wiring", 8).
  Scenario 6 expected the truncated file to stay gone, but the prefill
  writes the same chunk again under the same name. The check now
  expects the scan to drop the file and the prefill to write it again.
- System-end fix (481b704), scenario 6 check (d1f38e5). `ds4_test --server`
  covers `kvchunk_system_end_pos`, and 6 of 6 code mutations make it
  fail. `kilogram/check` passes on d1f38e5.

- Second GPU e2e run, 2026-11-30 at 633d402: 6 of 6 scenarios pass.
  A continuation loaded 8,857 tokens with a head in 33 ms and replayed
  20 tokens. A fork hit the shared prefix. A restart hit after the
  scan. A truncated chunk was dropped, and the load used its ancestor.
  A 2,048-token chunk save took 7 ms, and 18 ms with a head (page
  cache, scratch directory).

- Independent test pass (71ae84d, 61494cc, c392cf2): a randomized
  model test of the file layer with its own parser and hash chain,
  hostile-index and broken-rule-6 tests of the core, and exhaustive
  tests of the server's key helpers. It found no violation of a rule
  or of a stated guarantee.

- Metrics (577c01c, c550cb8, f4a65b8), branch `wip/kvchunk-metrics` on
  `kilogram/metrics`: `ds4_kv_chunk_*` series for saves, bytes written,
  reclaim, loads, restored, replayed and prefilled tokens, time, and
  store size. `tests/test_metrics.c` renders and checks each one.
  `kilogram/check` passes on f4a65b8. No GPU run yet. See "Decisions in
  the metrics".

Known limits from the test pass (accepted, not fixed):

1. After the clock steps back, a new save has the oldest mtime, so the
   reclaim takes it first. Rule 6 still holds. A test shows this with
   `KVCHUNK_KNOWN_DEFECTS=1`.
2. A save that fails for lack of chunk room can still delete heads,
   also a head of a live chain. A head is always losable (rule 7).
3. A file of another format version under a planned name counts twice
   against the budget until the save replaces it.
4. Lookup ranks equal text lengths by last use. Chains with the same
   text and different hidden tokens tie.

Next:

1. (done, see above)
2. (done) An independent test pass over the core, the file layer and the
   wiring.
3. `docs/SERVER.md` does not describe `--kv-chunk-store` yet.
4. Prod sets `--kv-cache-continued-interval-tokens 0`, so the chunk store
   would make no prefill cuts there. Decide the interval before a
   deploy turns the flag on.
5. No test reads the `ds4_kv_chunk_*` series from a running server.
   `tests/kvchunk_server_e2e.sh` could scrape `/metrics` and compare it
   with the log lines it already parses.

Decisions in the server wiring:

1. The budget split is the simplest one: a quarter of
   `--kv-disk-space-mb` for heads, the rest for chunks. The default is
   4096 MiB, as for the old store.
2. Locks: `inference_mu` (recursive), then `kv_mu` around each store
   call. A slot's chain changes only under `kv_mu`. `tool_mu` is taken
   under `inference_mu` only. No new mutex.
3. Saves are synchronous under those locks. A long save stalls the other
   slots.
4. Text keys. System-end and prefill-cut: the request text bytes that
   the anchor covers, then the rendering of the tokens after it, when
   that rendering is the request's next bytes. Else no key. Turn-end,
   evict and shutdown: the remembered visible text, else the rendering
   of the session's tokens, as the old store does.
5. A cut falls at the first prefill chunk boundary at least one interval
   past the last cut. Cuts start past the live reuse or past the loaded
   chain, because a save below the chain's tip fails.
6. System-end is skipped when a chunk load hit or the live session was
   reused. It saves at the start of the last user turn before the first
   assistant turn, found by the ChatML markers `<|im_start|>user` and
   `<|im_start|>assistant`. When there is no such turn, or the prefix is
   shorter than `--kv-cache-min-tokens`, one log line gives the reason.
7. Raw completions (`/v1/completions`) do not load, cut, or save at
   system-end or turn-end. An evict still saves any session.
8. A load that fails invalidates the session, resets the chain, and
   prefills in full. It deletes nothing.
9. The chunk store opens in `main` or the server exits 1. The old store
   continues when its open fails.
10. Without the split, the old store serves and one warning line says
    so. `--kv-chunk-store` without `--kv-disk-dir` exits 2.

Found in the server wiring:

1. A chunk hit sets no old-store ext flags. So the Responses
   missing-reasoning warning can fire after a chunk hit, and a thinking
   visible continuation is not known.
2. The tool-memory restore for messages and the canonicalize rebuild
   from disk do nothing in chunk mode.
3. A hit with `head_end == 0` syncs from 0 and gets no head at the
   chain's end until the next save.
4. System-end repeats the prefill-failure block a third time. It also
   ignores `--kv-cache-cold-max-tokens`.
5. The chain-tip rule (decision 5) is a trap for any new trigger: a save
   below the tip fails, and the server must not ask for one.
6. `kvchunk_anchor_key_len` needs an engine to render, so only its pure
   part has a CPU test. The e2e script checks the keys on a GPU.
7. A turn-end save is skipped when the request ends in an error.
8. Qwen ChatML writes roles as text, so `ds4_token_user` and
   `ds4_token_assistant` return -1 for Qwen. So
   `kv_cache_chat_anchor_pos` never finds a system end in a Qwen prompt.
   The role markers belong in the engine's vocab (`ds4.c`), which this
   branch does not change. So the server holds them. The old store has
   the same gap: its cold chat-anchor checkpoint never fires on Qwen,
   and it falls back to a whole-prompt cold checkpoint. That is not
   changed here.

Decisions in the metrics:

1. The series are a new family. The old store's `ds4_kv_cache_stored*`
   series have no labels and count other events, so none fits.

   | series | type | labels | measures |
   |---|---|---|---|
   | `ds4_kv_chunk_saves_total` | counter | `trigger` | saves that succeeded; some write no file |
   | `ds4_kv_chunk_save_failures_total` | counter | | saves that committed nothing |
   | `ds4_kv_chunk_written_bytes_total` | counter | `file`: chunk, head | sizes of the files saves committed |
   | `ds4_kv_chunk_reclaimed_files_total` | counter | | files the reclaim deleted |
   | `ds4_kv_chunk_save_seconds_total` | counter | `trigger` | save time, failed saves included |
   | `ds4_kv_chunk_loads_total` | counter | `status`: hit, miss, failed | loads |
   | `ds4_kv_chunk_returns_total` | counter | `result`: new, end, shallow, miss | loads of a conversation against the end of its last save |
   | `ds4_kv_chunk_restored_tokens_total` | counter | | `head_end` of each hit: tokens the loaded state covers |
   | `ds4_kv_chunk_replayed_tokens_total` | counter | | `n_tokens - head_end` of each hit |
   | `ds4_kv_chunk_prefilled_tokens_total` | counter | | prompt tokens minus `head_end` of each load, hit or miss |
   | `ds4_kv_chunk_load_seconds_total` | counter | | load time |
   | `ds4_kv_chunk_store_bytes` | gauge | `file`: chunk, head | bytes counted against the budgets |
   | `ds4_kv_chunk_store_entries` | gauge | | chunk files in the index |

   With every label value seen, that is 28 series.
2. The tokens a hit loads from disk have no new series. They are
   `ds4_reused_tokens_by_source_total{source="disk-chunk"}`, which
   counts at prompt completion. A request that fails in prefill after a
   hit is not counted there.
3. The save result gives the chunk and head sizes apart. The log line
   keeps their sum in `bytes=`.
4. The size gauges are sampled under `kv_mu` at open and after each
   save and load. The scrape takes no server lock, and a save can hold
   `kv_mu` for seconds. `ds4_kvchunk_stats_get` walks the index once, in
   memory.
5. Unlabeled series render from the start, as 0 when the store is off.
   Labeled series appear at their first event, as `ds4_requests_total`
   does.
6. The mean save time is the seconds over saves plus failures. The times
   are the ones the log lines print. The seconds carry the `trigger`,
   a failed save included. The failures have no label, so the mean of one
   trigger is exact only while no save of it failed.
7. `ds4_kv_chunk_prefilled_tokens_total` adds the prompt length minus
   `head_end` for each load, also for a miss and a failure. A miss
   counts the whole prompt. A request that fails in prefill after the
   load still counts. The server feeds it at the load, from the
   request prompt on a miss and from the loaded prompt on a hit.

8. The load, saved and live-miss log lines carry `conv=` and `sys=`.
   `sys` names the system part of the prompt: the tokens before the system
   end. `conv` names the conversation: the tokens before the first
   assistant marker that follows the first user marker. An id is the first
   12 hex characters of SHA-256 over a salt and the SHA-256 of those token
   ids. The salt is 32 random bytes made at each start, held in memory
   and never logged, so an id names a conversation within one run only. A
   prompt with no such boundary, and a raw completion, print `-`.
9. A table of 1024 entries keeps the `end=` of the last save of each
   `conv`. It is in memory, replaces the least recently used entry, and is
   guarded by `kv_mu` like the saves and loads it serves. Each load line
   prints `last=` from it, 0 if the conversation is not in it. The load
   counts `ds4_kv_chunk_returns_total`: `new` when the conversation is not
   in the table, `end` when `head_end` reaches `last`, `shallow` when it
   restores less, and `miss` when it restores nothing. A failed load has
   `head_end` 0. No id is a label value.
10. The slot keeps the ids of the session it holds. A request replaces them
   after the evict save, so an evict save logs the evicted session's ids.

Found in the metrics:

1. A write that fails is not counted in the written bytes: a failed
   temp file, a chunk the commit rejects, a head the index rejects. These
   paths are rare, and each logs a warning.
2. The load time includes the wait for `inference_mu`, the tokenization
   of the rest of the text, and the tool-map restore, as the log line
   does. The save time starts after `inference_mu` is taken.
3. A hit with `head_end == 0` counts as a hit and replays all of its
   `n_tokens`.
4. `ds4_kv_chunk_reclaimed_files_total` counts only the reclaim. The
   files a load drops are not counted, because `files_dropped` also
   counts files that were gone. The files the scan deletes at open are
   only logged.

Decisions in the file layer:

1. The chunk header has no payload ABI field. The root (the state
   identity) covers the ABI.
2. A cursor is the position as 4 bytes, then 12 zero bytes (Qwen).
3. `want_head` decides every head. At an existing checkpoint the save
   writes only the head.
4. A new chunk needs the engine cursor at or past its end. A head needs
   the cursor at its end.
5. An engine failure during a load deletes no file and ends the load
   as FAILED. A file the store's checks reject is deleted, and the load
   tries the next match.
6. A failed touch during a load is logged, and the load stands.
7. A failed delete is logged. The entry still leaves the index, so the
   budget counts too few bytes until the next scan.
8. The caller passes `now`. Each call rounds it down to a minute.
9. A root change needs a close and an open with the new root.

Found in the file layer:

1. `ds4_kvstore_set_metrics_fn` is not on `kilogram/kvcache`. Only
   `kilogram/metrics` has it. "Phases" assumes the store keeps it.
2. The core accepts mixed roots in one index. The store uses one root
   per directory, as decision 4 of phase 1 says.
3. Deferred: load the head only when the live session shares the
   prefix (step 5 of "Life of a request").

Found in the policy core, not in the rules above:

1. A save that finds its hash on disk keeps the old file. It can then
   lose a text key that the new save wanted. A later save supplies it.
2. Plan, touch and commit of one store must not interleave between
   slots. The server holds one lock around them.
3. When a chunk is written again below children that are still on
   disk, it gets the newest child's time, not the clock. This keeps
   rule 6 after the clock steps back.

Decisions in phase 1 (see "Phase 1" for the format):

1. MTP rows are zeroed by begin (open point 4 is closed for split
   loads). A full load still restores them.
2. The split load also clears the image checkpoints and the MTP draft
   state. The full load keeps them.
3. The head does not hash its tokens. The load checks only their count.
   The store binds a head to its chain.
4. A blob does not carry the state identity. The store keeps one
   directory per identity.
5. The identity reads the steering file at call time. A live change of
   the steering scale does not invalidate saved state, so the server
   must compute the identity again after one.
6. The GGUF header is in the identity, the tensor data is not. Two
   files with the same header and other weights get the same identity.
7. Unsupported sessions get an error and do not change. A supported
   session that gets a row load without a begin is invalidated, as for
   any load failure.

Open questions:

1. Does `kilogram/check` need a context filter? The build context sends
   every file except `.git`. A local CPU build left `.o` files in the
   tree, and the incremental check copied them into its object cache
   (`ds4-strix-halo`). See the phase 1 report.

Findings from the driver work:

1. `ds4_session_sync` counts prefill chunks from the start of each
   call, not from position 0. A sync that reuses a cached prefix at P
   makes boundaries at P + k * chunk. So the rule "a cut falls on a
   chunk boundary that exists today" depends on where the sync started.
   T7 measures whether this matters (P1 vs P2).
2. Today's payload stores the MTP rows, and a load restores them.
   Prefill does not write them, so a payload after a prefill has 0 MTP
   rows. After a decode it has about as many as the token rows. Rows
   below the first decode position were never written (open point 4).
3. The mrope delta is a head field, but it stays 0 for text. It does not
   change between two text states.
