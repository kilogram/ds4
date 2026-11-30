#ifndef DS4_KVCHUNK_H
#define DS4_KVCHUNK_H

/* Policy core of the disk KV chunk store (docs/design/kv-chunk-store.md).
 *
 * This module does no IO and knows no engine.  It keeps the in-memory index
 * of chunk files and the live chain of each slot, and it turns facts into
 * plans: what to save, whether to write a head, which checkpoint to resume
 * from, which files to touch, which files to delete.  The caller performs
 * each plan on disk and reports the outcome back with a commit or apply
 * call.  Only those calls change state.
 *
 * Terms (see the design note): a checkpoint is a position in a token chain;
 * its token hash is H_n = hash(H_n-1, ids of the interval), and H_0 is the
 * root, the engine's state identity.  A chunk is the interval between two
 * checkpoints, one file named by its end hash.  A head is the fixed state
 * at a checkpoint, a second file with the same hash.  A text key is (text
 * length, text hash).
 *
 * Invariants.  The number in brackets is the rule in the design note.
 *
 * I1 [1]  An entry's content fields never change after it is added.  A
 *         second add of the same hash with other content is rejected.  A
 *         readable head is never replaced (set_head rejects it).
 * I2 [2]  Every chunk names a parent hash.  A chunk at start 0 names a root
 *         value; any other chunk names a chunk.  When both are readable and
 *         in the index, child.start == parent.end and child.start_cursor ==
 *         parent.end_cursor.  add() rejects the later of a mismatched pair,
 *         whichever arrives first.
 * I3 [2]  A chain is complete when every entry from the leaf to a start-0
 *         entry whose parent is this index's root is present and readable,
 *         and every link satisfies I2.  Lookup and load use complete chains
 *         only.
 * I4 [3]  Lookup matches text keys only.  Foreign entries are never in the
 *         text map and never parents.  An entry of another root is never a
 *         candidate: its chain does not reach this index's root (I3).
 * I5 [4]  A live chain is derived from tokens: its ids are exactly the ids
 *         it has hashed, [0, tip end), and each checkpoint hash is the hash
 *         of those ids at its cut.  Before each save the chain keeps only
 *         its checkpoints at or below the common prefix with the session's
 *         tokens.  The chain changes only in commit_save, chain_adopt and
 *         chain_reset.  A failed write is never committed, so the next save
 *         covers a longer interval and no chunk ever names a missing parent.
 * I6 [5]  Several entries can have the same text key.  Each is a candidate.
 * I7 [6]  A parent's last_use is never older than its child's, provided the
 *         caller performs touch plans in order and stops at the first
 *         failure.  commit_save rejects a new chunk whose parent was not
 *         touched.  check() reports a violation.  plan_reclaim reports every
 *         victim that would strand a surviving child.
 * I8 [7]  A head can be removed at any time.  No decision assumes a head
 *         exists: the last disk head is always read from the index.
 * I9 [8]  Any subset of the files is a valid index: add() in any order
 *         gives the same index, apart from which half of a mismatched pair
 *         (I2) is rejected.
 * I10     A live chain checkpoint is never a reclaim victim.  Neither are
 *         the pending save's target, its head, or the chain of its parent.
 * I11     The totals equal the sums over the entries; key_lengths holds each
 *         text length of a readable entry once, ascending.  check() walks
 *         the whole structure and verifies I2, I7, I11 and the tables.
 *         chain_check() verifies I5 for one live chain.
 *
 * Out of memory exits the process, as in ds4_kvstore.c.  Every other error
 * is a ds4_kvchunk_status; functions that take err/err_len (both may be 0)
 * also write a message with the hashes and positions involved. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DS4_KVCHUNK_HASH_BYTES 32
#define DS4_KVCHUNK_CURSOR_BYTES 16

typedef struct { uint8_t b[DS4_KVCHUNK_HASH_BYTES]; } ds4_kvchunk_hash;
/* The engine's row position.  Opaque to the store: compared, never read. */
typedef struct { uint8_t b[DS4_KVCHUNK_CURSOR_BYTES]; } ds4_kvchunk_cursor;

/* out = H(prev || bytes).  The store encodes token ids as 4-byte little
 * endian values, in order, so bytes holds 4 * n ids.  The real store passes
 * SHA-256; the tests pass a deterministic stand-in. */
typedef void (*ds4_kvchunk_hash_fn)(void *ud,
                                    const uint8_t prev[DS4_KVCHUNK_HASH_BYTES],
                                    const uint8_t *bytes, size_t len,
                                    uint8_t out[DS4_KVCHUNK_HASH_BYTES]);

typedef enum {
    DS4_KVCHUNK_OK = 0,
    DS4_KVCHUNK_ERR_DUPLICATE,       /* same hash, other content (I1) */
    DS4_KVCHUNK_ERR_PARENT_MISMATCH, /* start or cursor != parent end (I2) */
    DS4_KVCHUNK_ERR_SHORT_FILE,      /* file size != size its header gives */
    DS4_KVCHUNK_ERR_RANGE,           /* bad argument: end <= start, a parent
                                      * link that cannot be, a missing head
                                      * or facts, a count off the list */
    DS4_KVCHUNK_ERR_NOT_FOUND,       /* no entry with that hash */
    DS4_KVCHUNK_ERR_POSITION,        /* save at 0, below the tip, or past
                                      * the tokens */
    DS4_KVCHUNK_ERR_STALE_PLAN,      /* chain, tokens or index changed */
    DS4_KVCHUNK_ERR_HASH_MISMATCH,   /* loaded ids do not give the names */
    DS4_KVCHUNK_ERR_INCOMPLETE,      /* chain is broken (I3) */
    DS4_KVCHUNK_ERR_CLOCK,           /* commit clock breaks rule 6 (I7) */
} ds4_kvchunk_status;

const char *ds4_kvchunk_status_name(ds4_kvchunk_status st);

/* Facts from one chunk file: its header and fstat.  For a foreign file
 * (unknown version byte) only hash, bytes and last_use are meaningful;
 * set the rest to zero. */
typedef struct {
    ds4_kvchunk_hash hash;
    bool foreign;
    ds4_kvchunk_hash parent;     /* a root value when start == 0 */
    uint32_t start, end;         /* token positions, [start, end) */
    ds4_kvchunk_cursor start_cursor, end_cursor;
    bool has_text_key;
    uint64_t text_len;           /* bytes */
    ds4_kvchunk_hash text_hash;
    uint64_t bytes;              /* file size */
    uint64_t last_use;           /* mtime, whole seconds, caller-rounded */
} ds4_kvchunk_chunk;

/* Facts from one head file.  present == false means no head file. */
typedef struct {
    bool present;
    bool foreign;
    uint64_t bytes;
    uint64_t last_use;           /* the head file's own mtime */
} ds4_kvchunk_head;

typedef struct {
    ds4_kvchunk_chunk chunk;
    ds4_kvchunk_head head;
} ds4_kvchunk_entry;

typedef struct ds4_kvchunk ds4_kvchunk;
typedef struct ds4_kvchunk_chain ds4_kvchunk_chain;

/* ---- index ---- */

ds4_kvchunk *ds4_kvchunk_new(const ds4_kvchunk_hash *root,
                             ds4_kvchunk_hash_fn hash, void *hash_ud);
void ds4_kvchunk_free(ds4_kvchunk *kc);

/* Add one chunk file found by the scan.  declared_bytes is the size its
 * header gives; a readable file of another size is rejected.  An identical
 * second add is a no-op. */
ds4_kvchunk_status ds4_kvchunk_add(ds4_kvchunk *kc, const ds4_kvchunk_chunk *c,
                                   uint64_t declared_bytes,
                                   char *err, size_t err_len);
/* Record the head file of an entry, after the scan found it or a save
 * renamed it.  A readable head may replace only an absent or foreign one;
 * a second set of the same size is a no-op. */
ds4_kvchunk_status ds4_kvchunk_set_head(ds4_kvchunk *kc,
                                        const ds4_kvchunk_hash *hash,
                                        const ds4_kvchunk_head *head,
                                        uint64_t declared_bytes,
                                        char *err, size_t err_len);
/* After the head file was deleted. */
ds4_kvchunk_status ds4_kvchunk_clear_head(ds4_kvchunk *kc,
                                          const ds4_kvchunk_hash *hash);
/* After the chunk file (and its head) were deleted.  Children stay; their
 * chains become incomplete.  A live chain that names the entry is cut back
 * by its next save. */
ds4_kvchunk_status ds4_kvchunk_remove(ds4_kvchunk *kc,
                                      const ds4_kvchunk_hash *hash);

bool ds4_kvchunk_get(const ds4_kvchunk *kc, const ds4_kvchunk_hash *hash,
                     ds4_kvchunk_entry *out);

/* The distinct text-key lengths <= max_len, ascending.  The caller hashes
 * the request text once and emits a digest at each.  Free with free(). */
uint64_t *ds4_kvchunk_key_lengths(const ds4_kvchunk *kc, uint64_t max_len,
                                  size_t *n_out);

typedef struct {
    size_t entries;
    size_t foreign;
    size_t heads;            /* head files, foreign ones included */
    uint64_t chunk_bytes;
    uint64_t head_bytes;
    size_t keyless;          /* readable, no text key: reachable only through
                              * a child's chain */
    size_t keyless_leaves;   /* keyless and no readable child: no lookup can
                              * reach them; they age out */
} ds4_kvchunk_stats;

void ds4_kvchunk_stats_get(const ds4_kvchunk *kc, ds4_kvchunk_stats *out);

/* out = the token hash of ids after prev, as the index computes it.  The
 * file layer checks a chunk's ids against its name with it. */
void ds4_kvchunk_token_hash(const ds4_kvchunk *kc, const ds4_kvchunk_hash *prev,
                            const int *ids, size_t n, ds4_kvchunk_hash *out);

bool ds4_kvchunk_chain_complete(const ds4_kvchunk *kc,
                                const ds4_kvchunk_hash *leaf);
/* The chain of leaf, root to leaf, or NULL if it is not complete (I3).
 * Free with free(). */
ds4_kvchunk_hash *ds4_kvchunk_path(const ds4_kvchunk *kc,
                                   const ds4_kvchunk_hash *leaf, size_t *n_out);

/* Walk the whole index and verify I1-I3, I7 and I11. */
bool ds4_kvchunk_check(const ds4_kvchunk *kc, char *err, size_t err_len);

/* ---- live chain: one per slot ---- */

typedef struct {
    ds4_kvchunk_hash hash;
    uint32_t end;
} ds4_kvchunk_checkpoint;

ds4_kvchunk_chain *ds4_kvchunk_chain_new(void);
void ds4_kvchunk_chain_free(ds4_kvchunk_chain *ch);
/* A new or lost session: no checkpoints. */
void ds4_kvchunk_chain_reset(ds4_kvchunk_chain *ch);
size_t ds4_kvchunk_chain_len(const ds4_kvchunk_chain *ch);
/* Checkpoint i, root first.  i >= chain_len exits the process. */
ds4_kvchunk_checkpoint ds4_kvchunk_chain_at(const ds4_kvchunk_chain *ch, size_t i);
/* The ids the chain has hashed, [0, tip end).  Valid until the chain
 * changes. */
const int *ds4_kvchunk_chain_ids(const ds4_kvchunk_chain *ch, uint32_t *n_out);
/* Verify the chain against the index: every checkpoint present and
 * readable, linked, and its hash equal to the hash of the chain's ids. */
bool ds4_kvchunk_chain_check(const ds4_kvchunk *kc, const ds4_kvchunk_chain *ch,
                             char *err, size_t err_len);

/* ---- save ---- */

typedef enum {
    DS4_KVCHUNK_SAVE_NEW,    /* write a chunk for [start, end) */
    DS4_KVCHUNK_SAVE_SAME,   /* end is the chain's tip: only a head can be
                              * added (start == end) */
    DS4_KVCHUNK_SAVE_EXISTS, /* the chunk exists: touch it, write nothing */
} ds4_kvchunk_save_kind;

typedef struct {
    ds4_kvchunk_save_kind kind;
    uint32_t start, end;         /* the ids are tokens[start, end) */
    ds4_kvchunk_hash parent;     /* the root when start == 0 */
    ds4_kvchunk_hash hash;       /* the checkpoint at end */
    size_t n_keep;               /* chain checkpoints kept by the derive */
} ds4_kvchunk_save_plan;

/* Plan a save of tokens[0, p) on a live chain.  Pure.  Derives the chain
 * from tokens (I5): the common prefix with the chain's ids, the
 * checkpoints at or below it that are still readable, and the tip they
 * leave.  p must be > that tip (or equal to it, for SAME) and <= n_tokens.
 * A foreign file with the planned hash gives NEW: the rename replaces it. */
ds4_kvchunk_status ds4_kvchunk_plan_save(const ds4_kvchunk *kc,
                                         const ds4_kvchunk_chain *ch,
                                         const int *tokens, uint32_t n_tokens,
                                         uint32_t p, ds4_kvchunk_save_plan *out,
                                         char *err, size_t err_len);

/* What the caller wrote for a NEW chunk. */
typedef struct {
    ds4_kvchunk_cursor start_cursor, end_cursor;
    bool has_text_key;
    uint64_t text_len;
    ds4_kvchunk_hash text_hash;
    uint64_t bytes;
} ds4_kvchunk_chunk_facts;

/* Record a save.  Call it for NEW only after the rename succeeded; never
 * after a failed write.  For SAME and EXISTS facts may be NULL.  The plan
 * is derived again from chain and tokens and must be unchanged, else
 * ERR_STALE_PLAN.  clock is the touch plan's clock.  The new entry gets
 * last_use = clock; its parent must already be at clock or newer and its
 * children (if any) at clock or older, else ERR_CLOCK.  On either error
 * after a rename, add() the file as the scan would.  The chain becomes the
 * plan's base plus the checkpoint at end. */
ds4_kvchunk_status ds4_kvchunk_commit_save(ds4_kvchunk *kc,
                                           ds4_kvchunk_chain *ch,
                                           const int *tokens, uint32_t n_tokens,
                                           const ds4_kvchunk_save_plan *sp,
                                           const ds4_kvchunk_chunk_facts *facts,
                                           uint64_t clock,
                                           char *err, size_t err_len);

typedef enum {
    DS4_KVCHUNK_TRIGGER_SYSTEM_END,
    DS4_KVCHUNK_TRIGGER_PREFILL_CUT,
    DS4_KVCHUNK_TRIGGER_TURN_END,
    DS4_KVCHUNK_TRIGGER_EVICT,
    DS4_KVCHUNK_TRIGGER_SHUTDOWN,
} ds4_kvchunk_trigger;

/* Whether the save should write a head at sp->end.  Never when a readable
 * head is already there (I1).  Always for system end, eviction and
 * shutdown.  Otherwise the T rule: the rows since the nearest readable
 * head on the chain, read from the index (I8), are >= head_bytes. */
bool ds4_kvchunk_want_head(const ds4_kvchunk *kc, const ds4_kvchunk_save_plan *sp,
                           ds4_kvchunk_trigger trigger, uint64_t head_bytes,
                           uint64_t row_bytes_per_token);

/* ---- lookup ---- */

typedef struct {
    uint64_t text_len;
    ds4_kvchunk_hash digest;
} ds4_kvchunk_text_key;

typedef struct {
    ds4_kvchunk_hash *path;  /* root..m; the last one is the match m */
    size_t n_path;
    size_t n_load;           /* path[n_load - 1] is h, the nearest readable
                              * head at or before m; 0: none, replay from 0 */
    uint32_t head_end;       /* end of h, 0 when n_load == 0 */
    uint32_t match_end;      /* end of m */
    uint64_t text_len;       /* m's text length: tokenizing resumes here */
    uint64_t last_use;       /* m's last_use */
} ds4_kvchunk_candidate;

typedef struct {
    ds4_kvchunk_candidate *c;
    size_t n;
} ds4_kvchunk_candidates;

/* Resume plans for the request whose text gave these digests, best first:
 * largest head_end, then longest match, then most recent, then hash bytes.
 * Only complete chains (I3).  Load rows for path[0, n_load) and the head
 * at path[n_load - 1]; replay the stored ids of [head_end, match_end); the
 * token list is the ids of the whole path.  Later candidates are fallbacks
 * for a file that fails.  A key given twice gives its candidates once. */
void ds4_kvchunk_lookup(const ds4_kvchunk *kc, const ds4_kvchunk_text_key *keys,
                        size_t n_keys, ds4_kvchunk_candidates *out);
void ds4_kvchunk_candidates_free(ds4_kvchunk_candidates *cs);

/* After a load: the chain becomes the candidate's path, and its ids the
 * loaded ids of that path (n_ids == match_end).  The ids must give every
 * hash on the path, else ERR_HASH_MISMATCH and the chain is unchanged. */
ds4_kvchunk_status ds4_kvchunk_chain_adopt(const ds4_kvchunk *kc,
                                           ds4_kvchunk_chain *ch,
                                           const ds4_kvchunk_candidate *c,
                                           const int *ids, uint32_t n_ids,
                                           char *err, size_t err_len);

/* ---- touch (rule 6) ---- */

typedef struct {
    ds4_kvchunk_hash hash;
    bool head;               /* the .kvh file, else the .kvc file */
} ds4_kvchunk_touch;

typedef struct {
    ds4_kvchunk_touch *item;
    size_t n;
    uint64_t clock;
} ds4_kvchunk_touch_list;

/* Files to set to out->clock, root to leaf, skipping any already at or
 * after it.  For a save: the chain up to the plan's checkpoint (the
 * existing one for EXISTS), then its head if it has one.  Only when every
 * touch succeeded, the caller writes the new chunk and head with mtime =
 * out->clock set on the temp file before the rename, so a new file is never
 * newer than its parent, even after a crash.  out->clock is clock, except
 * for a NEW chunk that already has children newer than clock (a file the
 * scan dropped, saved again after the clock stepped back): then it is the
 * newest child's time.  For a load: the path, then the head at h.
 * ERR_INCOMPLETE, with an empty list, when the chain is no longer complete
 * (I3): do not write or load.  Plan, touch and apply in one critical
 * section: an older plan applied after a newer one sets a parent back. */
ds4_kvchunk_status ds4_kvchunk_plan_touch_save(const ds4_kvchunk *kc,
                                               const ds4_kvchunk_save_plan *sp,
                                               uint64_t clock,
                                               ds4_kvchunk_touch_list *out);
ds4_kvchunk_status ds4_kvchunk_plan_touch_load(const ds4_kvchunk *kc,
                                               const ds4_kvchunk_candidate *c,
                                               uint64_t clock,
                                               ds4_kvchunk_touch_list *out);
/* The caller touched items [0, n_done) in order, and stopped at the first
 * failure.  Sets their last_use to the list's clock.  On ERR_NOT_FOUND the
 * items before the missing one are already set. */
ds4_kvchunk_status ds4_kvchunk_touch_applied(ds4_kvchunk *kc,
                                             const ds4_kvchunk_touch_list *tl,
                                             size_t n_done);
void ds4_kvchunk_touch_list_free(ds4_kvchunk_touch_list *tl);

/* ---- reclaim ---- */

typedef struct {
    uint64_t chunk_budget, head_budget;
    uint64_t incoming_chunk, incoming_head;
} ds4_kvchunk_budget;

typedef struct {
    ds4_kvchunk_hash hash;
    bool chunk;              /* delete the head file (if any), then the chunk
                              * file, then call remove(); else delete the head
                              * file only, then call clear_head() */
} ds4_kvchunk_victim;

typedef struct {
    ds4_kvchunk_victim *v;
    size_t n;
    bool chunks_fit;         /* false: no chunk victims; nothing unprotected
                              * would make room */
    bool heads_fit;          /* the same for heads */
    size_t stranded;         /* victims with a surviving child: a rule-6
                              * violation (I7); 0 when rule 6 holds */
} ds4_kvchunk_reclaim;

/* Victims that make room for the incoming sizes.  Chunks: oldest last_use
 * first, ties largest end first; never a checkpoint of a live chain, the
 * pending save's target or its parent's chain (I10); a chunk takes its
 * head.  Heads: their own budget and last_use order, after the chunk
 * victims; any head except the pending target's.  v holds the victims in
 * the order taken, and each kind stops at the first victim that makes it
 * fit.  pending may be NULL. */
void ds4_kvchunk_plan_reclaim(const ds4_kvchunk *kc, const ds4_kvchunk_budget *b,
                              const ds4_kvchunk_chain *const *chains,
                              size_t n_chains,
                              const ds4_kvchunk_save_plan *pending,
                              ds4_kvchunk_reclaim *out);
void ds4_kvchunk_reclaim_free(ds4_kvchunk_reclaim *r);

#endif
