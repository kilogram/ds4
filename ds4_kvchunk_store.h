#ifndef DS4_KVCHUNK_STORE_H
#define DS4_KVCHUNK_STORE_H

/* File layer of the disk KV chunk store (docs/design/kv-chunk-store.md).
 *
 * This module owns one KV directory and one policy core (ds4_kvchunk.h).  It
 * scans the directory into the core, and it performs the core's plans on
 * disk: chunk and head files, touches, deletions, chain loads.  Every
 * decision is the core's.  The engine is reached only through the function
 * table below; the server binds it to the ds4_session_* split calls.
 *
 * Files.  All integers are little endian.  <hash> is the token hash of the
 * checkpoint, 64 lowercase hex digits.  A file is written to <name>.tmp,
 * gets its mtime, and is renamed.  No file is changed after the rename.
 *
 *   <hash>.kvc   chunk: the rows and token ids of [start, end)
 *     off  len  field
 *       0    4  magic "DSKC"
 *       4    1  version, 1
 *       5    1  flags: bit 0 = the chunk has a text key and a tool map
 *       6    2  zero
 *       8    4  start position
 *      12    4  end position
 *      16   16  start cursor (the parent's end cursor)
 *      32   16  end cursor
 *      48   32  parent hash (the root, the engine state identity, at start 0)
 *      80    8  text length in bytes (0 without a text key)
 *      88   32  text hash, SHA-256 of the text (zero without a text key)
 *     120    8  rows bytes R
 *     128    8  tool map bytes M (0 without a text key)
 *     136       token ids: (end - start) x 4 bytes
 *               rows: R bytes, the engine's rows blob for [start, end)
 *               tool map: M bytes, opaque to the store
 *     size = 136 + 4 (end - start) + R + M
 *
 *   <hash>.kvh   head: the fixed state at the chunk's end
 *     off  len  field
 *       0    4  magic "DSKH"
 *       4    1  version, 1
 *       5    3  zero
 *       8   16  cursor (equal to the chunk's end cursor)
 *      24    8  head bytes B
 *      32       head: B bytes, the engine's head blob
 *     size = 32 + B
 *
 * A cursor holds the engine's row position as 4 bytes, then 12 zero bytes.
 * The token hash is SHA-256(parent hash || ids as 4-byte values); the text
 * hash is plain SHA-256 of the text bytes.  The root covers the payload ABI,
 * so the header carries no ABI field.
 *
 * Guarantees (S1-S8; the core's I1-I11 hold as well):
 *
 * S1  Open deletes the store's temp files (<hash>.kvc.tmp, <hash>.kvh.tmp),
 *     files the core rejects (short, bad header, broken link) and orphan
 *     heads.  It never deletes or reads any other name: old .kv files and
 *     their temps stay.
 * S2  A file of another version byte is foreign: its size and mtime count
 *     against the budget, its content is never read, and it ages out.
 * S3  A save renames a file only after every byte of it was written and its
 *     size equals the size its header gives.  A failed write leaves no file
 *     and commits nothing, so the next save covers a longer interval.
 * S4  One clock per save or load: now rounded down to a minute.  Touches run
 *     root to leaf and stop at the first failure; a new file gets the touch
 *     plan's clock before its rename.  So a parent's mtime is never older
 *     than its child's (rule 6).
 * S5  A load uses a chunk only after its header and size match the index
 *     and its ids give its name.  A file that fails these checks is deleted
 *     and removed from the index; a file that is gone leaves the index.  A
 *     file that exists but cannot be opened is kept, and the load skips
 *     every match that reads it.  The load then tries the next match.  An
 *     engine failure ends the load and deletes nothing: the files passed
 *     their checks, so the fault is taken as the engine's.
 * S6  A reclaim runs before each write, against the budgets, and never
 *     deletes a checkpoint of a chain the caller passes as live.
 * S7  Old .kv files are never counted, read, touched or deleted.
 * S8  The store calls the engine only from save and load, with the session
 *     the caller passes.
 *
 * Threads: the store has no lock.  The caller serializes every call on one
 * store, and holds the same lock across a save or load and any engine call
 * on that session.  One server uses one directory (rule 9); the store does
 * not check it.
 *
 * Out of memory exits the process, as in ds4_kvchunk.c. */

#include "ds4_kvchunk.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* The engine's split API for one session.  The functions get the session
 * pointer the caller passes to save or load.  Positions are token counts:
 * for Qwen the engine's row cursor is the position.  Return 0 on success. */
typedef struct {
    /* Exact size of the rows blob for [from, to); 0 when unsupported. */
    uint64_t (*rows_bytes)(void *session, uint32_t from, uint32_t to);
    /* Exact size of the head blob; 0 when unsupported. */
    uint64_t (*head_bytes)(void *session);
    /* Average rows bytes per token, for the head rule (T rule). */
    uint64_t (*row_bytes_per_token)(void *session);
    /* 0 and *pos = the position when a split save is possible now. */
    int (*cursor)(void *session, uint32_t *pos);
    int (*save_rows)(void *session, FILE *fp, uint32_t from, uint32_t to,
                     char *err, size_t err_len);
    int (*save_head)(void *session, FILE *fp, char *err, size_t err_len);
    int (*load_begin)(void *session, char *err, size_t err_len);
    int (*load_rows)(void *session, FILE *fp, uint32_t from, uint32_t to,
                     uint64_t bytes, char *err, size_t err_len);
    int (*load_head)(void *session, FILE *fp, uint64_t bytes,
                     const int *tokens, uint32_t n_tokens,
                     char *err, size_t err_len);
} ds4_kvchunk_store_engine;

typedef enum {
    DS4_KVCHUNK_STORE_LOG_INFO,
    DS4_KVCHUNK_STORE_LOG_WARNING,
} ds4_kvchunk_store_log_level;

typedef struct {
    const char *dir;                     /* created if missing (one level) */
    ds4_kvchunk_hash root;               /* ds4_engine_state_identity */
    uint64_t chunk_budget, head_budget;  /* bytes */
    ds4_kvchunk_store_engine engine;
    /* Events the calls do not return: files dropped, temps deleted,
     * reclaims, a head that failed after its chunk.  May be NULL. */
    void (*log)(void *ud, ds4_kvchunk_store_log_level level, const char *msg);
    void *log_ud;
} ds4_kvchunk_store_config;

typedef struct ds4_kvchunk_store ds4_kvchunk_store;

/* Open the directory and scan it (S1, S2).  NULL with err set when the
 * directory cannot be opened or created.  A root change (a new state
 * identity) needs a close and an open with the new root. */
ds4_kvchunk_store *ds4_kvchunk_store_open(const ds4_kvchunk_store_config *cfg,
                                          char *err, size_t err_len);
void ds4_kvchunk_store_close(ds4_kvchunk_store *st);

/* The index, read only: stats, entries, check. */
const ds4_kvchunk *ds4_kvchunk_store_index(const ds4_kvchunk_store *st);

/* ---- save ---- */

typedef struct {
    void *session;                       /* passed to the engine calls */
    ds4_kvchunk_chain *chain;            /* the slot's live chain */
    const int *tokens;                   /* the session's token list */
    uint32_t n_tokens;
    uint32_t pos;                        /* save tokens[0, pos) */
    ds4_kvchunk_trigger trigger;
    /* The text of tokens[0, pos), when the client will send it back: the
     * chunk's text key.  NULL for none.  Used only by a new chunk. */
    const char *text;
    size_t text_len;
    /* The tool-call map for that text, stored with it.  Only with text. */
    const void *tool_map;
    size_t tool_map_len;
    /* Every slot's live chain; the reclaim never deletes their files. */
    const ds4_kvchunk_chain *const *live;
    size_t n_live;
    uint64_t now;                        /* seconds since the epoch */
} ds4_kvchunk_store_save_args;

typedef struct {
    ds4_kvchunk_save_kind kind;
    uint32_t start, end;
    bool chunk_written;                  /* a new chunk file */
    bool head_written;
    /* Sizes of the files this save committed; 0 for a file it did not
     * commit.  A write that failed is not counted. */
    uint64_t chunk_bytes_written;
    uint64_t head_bytes_written;
    size_t files_deleted;                /* by the reclaim; set for every
                                          * return, a failed save too */
} ds4_kvchunk_store_save_result;

/* Save tokens[0, pos) of the session: plan, reclaim, touch, write, commit.
 * A new chunk needs the engine's cursor at or past pos; a head needs it at
 * pos.  true when the chain now ends at pos.  false, with err set, when
 * nothing was committed: a bad position, no room, a failed touch or a
 * failed chunk write.  A failed head after its chunk is logged, and the
 * result shows it. */
bool ds4_kvchunk_store_save(ds4_kvchunk_store *st,
                            const ds4_kvchunk_store_save_args *a,
                            ds4_kvchunk_store_save_result *out,
                            char *err, size_t err_len);

/* ---- load ---- */

typedef enum {
    /* No match, or every match failed before the engine was called: the
     * session and the chain are unchanged. */
    DS4_KVCHUNK_STORE_MISS,
    DS4_KVCHUNK_STORE_HIT,     /* the result is set */
    /* The engine began a load and none finished: the session's state is
     * not defined (invalidate it), and the chain is unchanged. */
    DS4_KVCHUNK_STORE_FAILED,
} ds4_kvchunk_store_load_status;

typedef struct {
    int *tokens;               /* the ids of the matched chain */
    uint32_t n_tokens;         /* the match's end position */
    /* The session is valid at head_end with tokens[0, head_end).  Replay
     * tokens[head_end, n_tokens), then the rest of the text.  0: no state
     * was loaded, and the session's state is not defined; sync it to the
     * whole list. */
    uint32_t head_end;
    uint64_t text_len;         /* request bytes covered; tokenize the rest */
    uint8_t *tool_map;         /* the matched chunk's tool-call map; NULL
                                * when it has none */
    size_t tool_map_len;
    size_t files_dropped;      /* files that failed a check or were gone,
                                * dropped by this load (S5); set for every
                                * status.  Skipped files do not count. */
} ds4_kvchunk_store_load_result;

/* Find the best match for the request text and load it into the session:
 * begin, the rows of each chunk, the head.  Then the chain becomes the
 * match's path, and the path is touched.  text NULL gives a miss.  err holds
 * the last failure, or "" when there was none.  Free the result with
 * ds4_kvchunk_store_load_result_free whatever the status. */
ds4_kvchunk_store_load_status ds4_kvchunk_store_load(ds4_kvchunk_store *st,
                                                     void *session,
                                                     ds4_kvchunk_chain *chain,
                                                     const char *text,
                                                     size_t text_len,
                                                     uint64_t now,
                                                     ds4_kvchunk_store_load_result *out,
                                                     char *err, size_t err_len);
void ds4_kvchunk_store_load_result_free(ds4_kvchunk_store_load_result *r);

#endif
