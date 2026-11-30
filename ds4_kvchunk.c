#include "ds4_kvchunk.h"

/* Implementation notes.
 *
 * Entries live in one dense array.  remove() moves the last entry into the
 * hole.  Three open-addressing tables hold entry indexes:
 *
 *   by_id      every entry, by hash; one entry per hash.
 *   by_text    readable entries with a text key, by (text_len, text_hash);
 *              several entries per key (rule 5).
 *   by_parent  readable entries, by parent hash; several per key.
 *
 * Linear probing, load factor at most 1/2, backward-shift deletion, no
 * tombstones.  Each slot caches the 64-bit code of its key, so probing and
 * deletion never read the entry.
 *
 * Positions strictly increase from parent to child (I2), and add() checks
 * both arrival orders, so a parent walk ends after at most n steps.  The
 * walks still stop at n steps and abort, as a guard against a broken
 * invariant. */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t code;
    int32_t idx;                 /* -1: empty */
} kc_slot;

typedef struct {
    kc_slot *s;
    size_t cap;                  /* 0 or a power of two */
    size_t used;
} kc_table;

typedef struct {
    uint64_t len;
    size_t count;
} kc_keylen;

struct ds4_kvchunk {
    ds4_kvchunk_hash root;
    ds4_kvchunk_hash_fn hash;
    void *hash_ud;
    ds4_kvchunk_entry *e;
    size_t n, cap;
    kc_table by_id, by_text, by_parent;
    kc_keylen *klen;             /* ascending by len */
    size_t n_klen, cap_klen;
    uint64_t chunk_bytes, head_bytes;
    size_t n_heads, n_foreign;
};

struct ds4_kvchunk_chain {
    ds4_kvchunk_checkpoint *cp;
    size_t n_cp, cap_cp;
    int *ids;                    /* [0, tip end) */
    size_t n_ids, cap_ids;
};

/* ---- helpers ---- */

static void kc_die(const char *msg) {
    fprintf(stderr, "ds4-kvchunk: %s\n", msg);
    exit(1);
}

static void *kc_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) kc_die("out of memory");
    return p;
}

static void *kc_xcalloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) kc_die("out of memory");
    return p;
}

static void *kc_grow(void *p, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap) return p;
    size_t c = *cap ? *cap : 8;
    while (c < need) {
        if (c > SIZE_MAX / 2 / elem) kc_die("size overflow");
        c *= 2;
    }
    p = realloc(p, c * elem);
    if (!p) kc_die("out of memory");
    *cap = c;
    return p;
}

static void kc_err(char *err, size_t err_len, const char *fmt, ...) {
    if (!err || !err_len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

/* The first 8 bytes in hex: enough to name a file in a message.  The
 * caller owns the buffer; two hashes in one message need two buffers. */
#define KC_HEX 17

static const char *hex8(const ds4_kvchunk_hash *h, char out[KC_HEX]) {
    static const char digits[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        out[2 * i] = digits[h->b[i] >> 4];
        out[2 * i + 1] = digits[h->b[i] & 15];
    }
    out[16] = '\0';
    return out;
}

static bool hash_eq(const ds4_kvchunk_hash *a, const ds4_kvchunk_hash *b) {
    return memcmp(a->b, b->b, DS4_KVCHUNK_HASH_BYTES) == 0;
}

static bool cursor_eq(const ds4_kvchunk_cursor *a, const ds4_kvchunk_cursor *b) {
    return memcmp(a->b, b->b, DS4_KVCHUNK_CURSOR_BYTES) == 0;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static uint64_t load64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

/* Mixed, so a weak test hash still spreads over the table. */
static uint64_t code_hash(const ds4_kvchunk_hash *h) {
    return mix64(load64(h->b) ^ mix64(load64(h->b + 8)));
}

static uint64_t code_text(uint64_t len, const ds4_kvchunk_hash *h) {
    return mix64(code_hash(h) ^ mix64(len ^ 0x9e3779b97f4a7c15ull));
}

/* ---- tables ---- */

static void tbl_put(kc_table *t, uint64_t code, int32_t idx) {
    size_t m = t->cap - 1;
    size_t i = (size_t)code & m;
    while (t->s[i].idx >= 0) i = (i + 1) & m;
    t->s[i].code = code;
    t->s[i].idx = idx;
}

static void tbl_insert(kc_table *t, uint64_t code, int32_t idx) {
    if ((t->used + 1) * 2 > t->cap) {
        kc_slot *old = t->s;
        size_t old_cap = t->cap;
        size_t cap = old_cap ? old_cap * 2 : 16;
        if (cap > SIZE_MAX / sizeof(*t->s)) kc_die("size overflow");
        t->s = kc_xmalloc(cap * sizeof(*t->s));
        t->cap = cap;
        for (size_t i = 0; i < cap; i++) t->s[i].idx = -1;
        for (size_t i = 0; i < old_cap; i++) {
            if (old[i].idx >= 0) tbl_put(t, old[i].code, old[i].idx);
        }
        free(old);
    }
    tbl_put(t, code, idx);
    t->used++;
}

/* The first slot at or after i, in probe order, that holds code; SIZE_MAX
 * at the first empty slot.  The load factor keeps an empty slot. */
static size_t tbl_scan(const kc_table *t, uint64_t code, size_t i) {
    size_t m = t->cap - 1;
    while (t->s[i].idx >= 0) {
        if (t->s[i].code == code) return i;
        i = (i + 1) & m;
    }
    return SIZE_MAX;
}

static size_t tbl_first(const kc_table *t, uint64_t code) {
    if (!t->cap) return SIZE_MAX;
    return tbl_scan(t, code, (size_t)code & (t->cap - 1));
}

static size_t tbl_next(const kc_table *t, uint64_t code, size_t i) {
    return tbl_scan(t, code, (i + 1) & (t->cap - 1));
}

static size_t tbl_find(const kc_table *t, uint64_t code, int32_t idx) {
    for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
        if (t->s[i].idx == idx) return i;
    }
    return SIZE_MAX;
}

static void tbl_remove(kc_table *t, uint64_t code, int32_t idx) {
    size_t i = tbl_find(t, code, idx);
    if (i == SIZE_MAX) kc_die("index table out of sync");
    size_t m = t->cap - 1;
    size_t j = i;
    for (;;) {
        j = (j + 1) & m;
        if (t->s[j].idx < 0) break;
        size_t home = (size_t)t->s[j].code & m;
        /* The slot at j stays if its home lies cyclically in (i, j]. */
        bool stays = i <= j ? (i < home && home <= j) : (i < home || home <= j);
        if (stays) continue;
        t->s[i] = t->s[j];
        i = j;
    }
    t->s[i].idx = -1;
    t->used--;
}

static void tbl_reindex(kc_table *t, uint64_t code, int32_t from, int32_t to) {
    size_t i = tbl_find(t, code, from);
    if (i == SIZE_MAX) kc_die("index table out of sync");
    t->s[i].idx = to;
}

/* ---- key lengths ---- */

static size_t klen_lower(const ds4_kvchunk *kc, uint64_t len) {
    size_t lo = 0, hi = kc->n_klen;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (kc->klen[mid].len < len) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void klen_add(ds4_kvchunk *kc, uint64_t len) {
    size_t i = klen_lower(kc, len);
    if (i < kc->n_klen && kc->klen[i].len == len) {
        kc->klen[i].count++;
        return;
    }
    kc->klen = kc_grow(kc->klen, &kc->cap_klen, kc->n_klen + 1, sizeof(*kc->klen));
    memmove(kc->klen + i + 1, kc->klen + i, (kc->n_klen - i) * sizeof(*kc->klen));
    kc->klen[i].len = len;
    kc->klen[i].count = 1;
    kc->n_klen++;
}

static void klen_del(ds4_kvchunk *kc, uint64_t len) {
    size_t i = klen_lower(kc, len);
    if (i >= kc->n_klen || kc->klen[i].len != len) kc_die("key length table out of sync");
    if (--kc->klen[i].count) return;
    memmove(kc->klen + i, kc->klen + i + 1, (kc->n_klen - i - 1) * sizeof(*kc->klen));
    kc->n_klen--;
}

/* ---- entries ---- */

static int32_t find_idx(const ds4_kvchunk *kc, const ds4_kvchunk_hash *h) {
    uint64_t code = code_hash(h);
    const kc_table *t = &kc->by_id;
    for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
        int32_t idx = t->s[i].idx;
        if (hash_eq(&kc->e[idx].chunk.hash, h)) return idx;
    }
    return -1;
}

static const ds4_kvchunk_entry *find_readable(const ds4_kvchunk *kc,
                                              const ds4_kvchunk_hash *h) {
    int32_t idx = find_idx(kc, h);
    if (idx < 0 || kc->e[idx].chunk.foreign) return NULL;
    return &kc->e[idx];
}

static bool head_readable(const ds4_kvchunk_entry *e) {
    return e->head.present && !e->head.foreign;
}

static void index_link(ds4_kvchunk *kc, int32_t idx) {
    const ds4_kvchunk_chunk *c = &kc->e[idx].chunk;
    tbl_insert(&kc->by_id, code_hash(&c->hash), idx);
    if (c->foreign) {
        kc->n_foreign++;
    } else {
        tbl_insert(&kc->by_parent, code_hash(&c->parent), idx);
        if (c->has_text_key) {
            tbl_insert(&kc->by_text, code_text(c->text_len, &c->text_hash), idx);
            klen_add(kc, c->text_len);
        }
    }
    kc->chunk_bytes += c->bytes;
    if (kc->e[idx].head.present) {
        kc->n_heads++;
        kc->head_bytes += kc->e[idx].head.bytes;
    }
}

static void index_unlink(ds4_kvchunk *kc, int32_t idx) {
    const ds4_kvchunk_chunk *c = &kc->e[idx].chunk;
    tbl_remove(&kc->by_id, code_hash(&c->hash), idx);
    if (c->foreign) {
        kc->n_foreign--;
    } else {
        tbl_remove(&kc->by_parent, code_hash(&c->parent), idx);
        if (c->has_text_key) {
            tbl_remove(&kc->by_text, code_text(c->text_len, &c->text_hash), idx);
            klen_del(kc, c->text_len);
        }
    }
    kc->chunk_bytes -= c->bytes;
    if (kc->e[idx].head.present) {
        kc->n_heads--;
        kc->head_bytes -= kc->e[idx].head.bytes;
    }
}

static void index_reindex(ds4_kvchunk *kc, int32_t from, int32_t to) {
    const ds4_kvchunk_chunk *c = &kc->e[from].chunk;
    tbl_reindex(&kc->by_id, code_hash(&c->hash), from, to);
    if (c->foreign) return;
    tbl_reindex(&kc->by_parent, code_hash(&c->parent), from, to);
    if (c->has_text_key) {
        tbl_reindex(&kc->by_text, code_text(c->text_len, &c->text_hash), from, to);
    }
}

static void entry_append(ds4_kvchunk *kc, const ds4_kvchunk_entry *e) {
    if (kc->n >= INT32_MAX) kc_die("too many entries");
    kc->e = kc_grow(kc->e, &kc->cap, kc->n + 1, sizeof(*kc->e));
    kc->e[kc->n] = *e;
    index_link(kc, (int32_t)kc->n);
    kc->n++;
}

static void entry_delete(ds4_kvchunk *kc, int32_t idx) {
    int32_t last = (int32_t)kc->n - 1;
    index_unlink(kc, idx);
    if (idx != last) {
        index_reindex(kc, last, idx);
        kc->e[idx] = kc->e[last];
    }
    kc->n--;
}

/* The stored form: fields a file kind does not carry are zero, so equality
 * and check() compare only facts. */
static ds4_kvchunk_chunk chunk_normal(const ds4_kvchunk_chunk *c) {
    ds4_kvchunk_chunk n;
    memset(&n, 0, sizeof(n));
    n.hash = c->hash;
    n.foreign = c->foreign;
    n.bytes = c->bytes;
    n.last_use = c->last_use;
    if (c->foreign) return n;
    n.parent = c->parent;
    n.start = c->start;
    n.end = c->end;
    n.start_cursor = c->start_cursor;
    n.end_cursor = c->end_cursor;
    n.has_text_key = c->has_text_key;
    if (c->has_text_key) {
        n.text_len = c->text_len;
        n.text_hash = c->text_hash;
    }
    return n;
}

/* Content fields: everything but last_use. */
static bool chunk_content_eq(const ds4_kvchunk_chunk *a, const ds4_kvchunk_chunk *b) {
    return hash_eq(&a->hash, &b->hash) && a->foreign == b->foreign &&
           hash_eq(&a->parent, &b->parent) && a->start == b->start &&
           a->end == b->end && cursor_eq(&a->start_cursor, &b->start_cursor) &&
           cursor_eq(&a->end_cursor, &b->end_cursor) &&
           a->has_text_key == b->has_text_key && a->text_len == b->text_len &&
           hash_eq(&a->text_hash, &b->text_hash) && a->bytes == b->bytes;
}

static bool link_ok(const ds4_kvchunk_chunk *parent, const ds4_kvchunk_chunk *child) {
    return parent->end == child->start &&
           cursor_eq(&parent->end_cursor, &child->start_cursor);
}

/* I2 for a readable chunk c that is not yet in the index: its range, its
 * known parent, and its children that arrived first. */
static ds4_kvchunk_status validate_links(const ds4_kvchunk *kc,
                                         const ds4_kvchunk_chunk *c,
                                         char *err, size_t err_len) {
    char ha[KC_HEX], hb[KC_HEX];
    if (c->end <= c->start) {
        kc_err(err, err_len, "chunk %s has range [%u, %u)",
               hex8(&c->hash, ha), c->start, c->end);
        return DS4_KVCHUNK_ERR_RANGE;
    }
    if (hash_eq(&c->parent, &c->hash)) {
        kc_err(err, err_len, "chunk %s names itself as parent", hex8(&c->hash, ha));
        return DS4_KVCHUNK_ERR_RANGE;
    }
    if (c->start > 0 && hash_eq(&c->parent, &kc->root)) {
        kc_err(err, err_len, "chunk %s names the root but starts at %u",
               hex8(&c->hash, ha), c->start);
        return DS4_KVCHUNK_ERR_RANGE;
    }
    const ds4_kvchunk_entry *p = find_readable(kc, &c->parent);
    if (p && !link_ok(&p->chunk, c)) {
        kc_err(err, err_len, "chunk %s starts at %u, its parent %s ends at %u "
               "(or the cursors differ)", hex8(&c->hash, ha), c->start,
               hex8(&c->parent, hb), p->chunk.end);
        return DS4_KVCHUNK_ERR_PARENT_MISMATCH;
    }
    uint64_t code = code_hash(&c->hash);
    const kc_table *t = &kc->by_parent;
    for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
        const ds4_kvchunk_chunk *child = &kc->e[t->s[i].idx].chunk;
        if (!hash_eq(&child->parent, &c->hash)) continue;
        if (!link_ok(c, child)) {
            kc_err(err, err_len, "chunk %s ends at %u, its child %s starts at %u "
                   "(or the cursors differ)", hex8(&c->hash, ha), c->end,
                   hex8(&child->hash, hb), child->start);
            return DS4_KVCHUNK_ERR_PARENT_MISMATCH;
        }
    }
    return DS4_KVCHUNK_OK;
}

/* The complete chain of leaf (I3) as entry indexes, root first.  false and
 * *out == NULL when the chain is broken. */
static bool walk(const ds4_kvchunk *kc, const ds4_kvchunk_hash *leaf,
                 int32_t **out, size_t *n_out) {
    int32_t *v = NULL;
    size_t n = 0, cap = 0;
    const ds4_kvchunk_hash *h = leaf;
    for (;;) {
        int32_t idx = find_idx(kc, h);
        if (idx < 0 || kc->e[idx].chunk.foreign) goto broken;
        const ds4_kvchunk_chunk *c = &kc->e[idx].chunk;
        if (n && !link_ok(c, &kc->e[v[n - 1]].chunk)) goto broken;
        if (n >= kc->n) kc_die("cycle in parent links");
        v = kc_grow(v, &cap, n + 1, sizeof(*v));
        v[n++] = idx;
        if (c->start == 0) {
            if (!hash_eq(&c->parent, &kc->root)) goto broken;
            break;
        }
        h = &c->parent;
    }
    for (size_t i = 0; i < n / 2; i++) {
        int32_t tmp = v[i];
        v[i] = v[n - 1 - i];
        v[n - 1 - i] = tmp;
    }
    *out = v;
    *n_out = n;
    return true;
broken:
    free(v);
    *out = NULL;
    *n_out = 0;
    return false;
}

static void token_hash(const ds4_kvchunk *kc, const ds4_kvchunk_hash *prev,
                       const int *ids, size_t n, ds4_kvchunk_hash *out) {
    if (n > SIZE_MAX / 4) kc_die("size overflow");
    uint8_t *buf = kc_xmalloc(n * 4);
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)ids[i];
        buf[4 * i] = (uint8_t)v;
        buf[4 * i + 1] = (uint8_t)(v >> 8);
        buf[4 * i + 2] = (uint8_t)(v >> 16);
        buf[4 * i + 3] = (uint8_t)(v >> 24);
    }
    kc->hash(kc->hash_ud, prev->b, buf, n * 4, out->b);
    free(buf);
}

/* ---- public: index ---- */

const char *ds4_kvchunk_status_name(ds4_kvchunk_status st) {
    switch (st) {
    case DS4_KVCHUNK_OK: return "ok";
    case DS4_KVCHUNK_ERR_DUPLICATE: return "duplicate";
    case DS4_KVCHUNK_ERR_PARENT_MISMATCH: return "parent mismatch";
    case DS4_KVCHUNK_ERR_SHORT_FILE: return "short file";
    case DS4_KVCHUNK_ERR_RANGE: return "range";
    case DS4_KVCHUNK_ERR_NOT_FOUND: return "not found";
    case DS4_KVCHUNK_ERR_POSITION: return "position";
    case DS4_KVCHUNK_ERR_STALE_PLAN: return "stale plan";
    case DS4_KVCHUNK_ERR_HASH_MISMATCH: return "hash mismatch";
    case DS4_KVCHUNK_ERR_INCOMPLETE: return "incomplete chain";
    case DS4_KVCHUNK_ERR_CLOCK: return "clock breaks rule 6";
    }
    return "unknown";
}

ds4_kvchunk *ds4_kvchunk_new(const ds4_kvchunk_hash *root,
                             ds4_kvchunk_hash_fn hash, void *hash_ud) {
    if (!root || !hash) kc_die("ds4_kvchunk_new needs a root and a hash");
    ds4_kvchunk *kc = kc_xcalloc(1, sizeof(*kc));
    kc->root = *root;
    kc->hash = hash;
    kc->hash_ud = hash_ud;
    return kc;
}

void ds4_kvchunk_free(ds4_kvchunk *kc) {
    if (!kc) return;
    free(kc->e);
    free(kc->by_id.s);
    free(kc->by_text.s);
    free(kc->by_parent.s);
    free(kc->klen);
    free(kc);
}

ds4_kvchunk_status ds4_kvchunk_add(ds4_kvchunk *kc, const ds4_kvchunk_chunk *c,
                                   uint64_t declared_bytes,
                                   char *err, size_t err_len) {
    char ha[KC_HEX];
    ds4_kvchunk_entry e;
    memset(&e, 0, sizeof(e));
    e.chunk = chunk_normal(c);
    if (!c->foreign && c->bytes != declared_bytes) {
        kc_err(err, err_len, "chunk %s is %llu bytes, its header gives %llu",
               hex8(&c->hash, ha), (unsigned long long)c->bytes,
               (unsigned long long)declared_bytes);
        return DS4_KVCHUNK_ERR_SHORT_FILE;
    }
    int32_t idx = find_idx(kc, &c->hash);
    if (idx >= 0) {
        if (chunk_content_eq(&kc->e[idx].chunk, &e.chunk)) return DS4_KVCHUNK_OK;
        kc_err(err, err_len, "chunk %s is already indexed with other content",
               hex8(&c->hash, ha));
        return DS4_KVCHUNK_ERR_DUPLICATE;
    }
    if (!c->foreign) {
        ds4_kvchunk_status st = validate_links(kc, &e.chunk, err, err_len);
        if (st != DS4_KVCHUNK_OK) return st;
    }
    entry_append(kc, &e);
    return DS4_KVCHUNK_OK;
}

static void head_account(ds4_kvchunk *kc, const ds4_kvchunk_head *h, bool add) {
    if (!h->present) return;
    if (add) {
        kc->n_heads++;
        kc->head_bytes += h->bytes;
    } else {
        kc->n_heads--;
        kc->head_bytes -= h->bytes;
    }
}

ds4_kvchunk_status ds4_kvchunk_set_head(ds4_kvchunk *kc,
                                        const ds4_kvchunk_hash *hash,
                                        const ds4_kvchunk_head *head,
                                        uint64_t declared_bytes,
                                        char *err, size_t err_len) {
    char ha[KC_HEX];
    int32_t idx = find_idx(kc, hash);
    if (idx < 0) {
        kc_err(err, err_len, "head %s has no chunk in the index", hex8(hash, ha));
        return DS4_KVCHUNK_ERR_NOT_FOUND;
    }
    if (!head->present) {
        kc_err(err, err_len, "head %s: set_head without a head; use clear_head",
               hex8(hash, ha));
        return DS4_KVCHUNK_ERR_RANGE;
    }
    if (!head->foreign && head->bytes != declared_bytes) {
        kc_err(err, err_len, "head %s is %llu bytes, its header gives %llu",
               hex8(hash, ha), (unsigned long long)head->bytes,
               (unsigned long long)declared_bytes);
        return DS4_KVCHUNK_ERR_SHORT_FILE;
    }
    ds4_kvchunk_entry *e = &kc->e[idx];
    if (head_readable(e)) {
        if (!head->foreign && head->bytes == e->head.bytes) return DS4_KVCHUNK_OK;
        kc_err(err, err_len, "head %s already has a readable file", hex8(hash, ha));
        return DS4_KVCHUNK_ERR_DUPLICATE;
    }
    head_account(kc, &e->head, false);
    e->head = *head;
    head_account(kc, &e->head, true);
    return DS4_KVCHUNK_OK;
}

ds4_kvchunk_status ds4_kvchunk_clear_head(ds4_kvchunk *kc,
                                          const ds4_kvchunk_hash *hash) {
    int32_t idx = find_idx(kc, hash);
    if (idx < 0 || !kc->e[idx].head.present) return DS4_KVCHUNK_ERR_NOT_FOUND;
    head_account(kc, &kc->e[idx].head, false);
    memset(&kc->e[idx].head, 0, sizeof(kc->e[idx].head));
    return DS4_KVCHUNK_OK;
}

ds4_kvchunk_status ds4_kvchunk_remove(ds4_kvchunk *kc,
                                      const ds4_kvchunk_hash *hash) {
    int32_t idx = find_idx(kc, hash);
    if (idx < 0) return DS4_KVCHUNK_ERR_NOT_FOUND;
    entry_delete(kc, idx);
    return DS4_KVCHUNK_OK;
}

bool ds4_kvchunk_get(const ds4_kvchunk *kc, const ds4_kvchunk_hash *hash,
                     ds4_kvchunk_entry *out) {
    int32_t idx = find_idx(kc, hash);
    if (idx < 0) return false;
    *out = kc->e[idx];
    return true;
}

uint64_t *ds4_kvchunk_key_lengths(const ds4_kvchunk *kc, uint64_t max_len,
                                  size_t *n_out) {
    size_t n = 0;
    while (n < kc->n_klen && kc->klen[n].len <= max_len) n++;
    uint64_t *v = kc_xmalloc(n * sizeof(*v));
    for (size_t i = 0; i < n; i++) v[i] = kc->klen[i].len;
    *n_out = n;
    return v;
}

static bool has_readable_child(const ds4_kvchunk *kc, const ds4_kvchunk_hash *h) {
    uint64_t code = code_hash(h);
    const kc_table *t = &kc->by_parent;
    for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
        if (hash_eq(&kc->e[t->s[i].idx].chunk.parent, h)) return true;
    }
    return false;
}

/* The newest last_use among the readable children of h; 0 when none. */
static uint64_t newest_child(const ds4_kvchunk *kc, const ds4_kvchunk_hash *h) {
    uint64_t newest = 0;
    uint64_t code = code_hash(h);
    const kc_table *t = &kc->by_parent;
    for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
        const ds4_kvchunk_chunk *c = &kc->e[t->s[i].idx].chunk;
        if (hash_eq(&c->parent, h) && c->last_use > newest) newest = c->last_use;
    }
    return newest;
}

void ds4_kvchunk_stats_get(const ds4_kvchunk *kc, ds4_kvchunk_stats *out) {
    memset(out, 0, sizeof(*out));
    out->entries = kc->n;
    out->foreign = kc->n_foreign;
    out->heads = kc->n_heads;
    out->chunk_bytes = kc->chunk_bytes;
    out->head_bytes = kc->head_bytes;
    for (size_t i = 0; i < kc->n; i++) {
        const ds4_kvchunk_chunk *c = &kc->e[i].chunk;
        if (c->foreign || c->has_text_key) continue;
        out->keyless++;
        if (!has_readable_child(kc, &c->hash)) out->keyless_leaves++;
    }
}

void ds4_kvchunk_token_hash(const ds4_kvchunk *kc, const ds4_kvchunk_hash *prev,
                            const int *ids, size_t n, ds4_kvchunk_hash *out) {
    token_hash(kc, prev, ids, n, out);
}

bool ds4_kvchunk_chain_complete(const ds4_kvchunk *kc,
                                const ds4_kvchunk_hash *leaf) {
    int32_t *v;
    size_t n;
    bool ok = walk(kc, leaf, &v, &n);
    free(v);
    return ok;
}

ds4_kvchunk_hash *ds4_kvchunk_path(const ds4_kvchunk *kc,
                                   const ds4_kvchunk_hash *leaf, size_t *n_out) {
    int32_t *v;
    size_t n;
    *n_out = 0;
    if (!walk(kc, leaf, &v, &n)) return NULL;
    ds4_kvchunk_hash *out = kc_xmalloc(n * sizeof(*out));
    for (size_t i = 0; i < n; i++) out[i] = kc->e[v[i]].chunk.hash;
    free(v);
    *n_out = n;
    return out;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

bool ds4_kvchunk_check(const ds4_kvchunk *kc, char *err, size_t err_len) {
    uint64_t chunk_bytes = 0, head_bytes = 0;
    size_t heads = 0, foreign = 0, readable = 0, keyed = 0;
    uint64_t *lens = kc_xmalloc(kc->n * sizeof(*lens));
    bool ok = false;

    if (kc->by_id.used != kc->n) {
        kc_err(err, err_len, "id table holds %zu of %zu entries", kc->by_id.used, kc->n);
        goto out;
    }
    for (size_t i = 0; i < kc->n; i++) {
        const ds4_kvchunk_entry *e = &kc->e[i];
        const ds4_kvchunk_chunk *c = &e->chunk;
        char hx[KC_HEX], ha[KC_HEX];
        hex8(&c->hash, hx);
        if (find_idx(kc, &c->hash) != (int32_t)i) {
            kc_err(err, err_len, "entry %s is not found by its hash", hx);
            goto out;
        }
        chunk_bytes += c->bytes;
        if (e->head.present) {
            heads++;
            head_bytes += e->head.bytes;
        } else if (e->head.foreign || e->head.bytes || e->head.last_use) {
            kc_err(err, err_len, "entry %s has head fields but no head", hx);
            goto out;
        }
        ds4_kvchunk_chunk normal = chunk_normal(c);
        if (!chunk_content_eq(&normal, c)) {
            kc_err(err, err_len, "entry %s is not in stored form", hx);
            goto out;
        }
        if (c->foreign) {
            foreign++;
            continue;
        }
        readable++;
        if (c->end <= c->start || hash_eq(&c->parent, &c->hash) ||
            (c->start > 0 && hash_eq(&c->parent, &kc->root))) {
            kc_err(err, err_len, "entry %s has a bad range [%u, %u) or root link",
                   hx, c->start, c->end);
            goto out;
        }
        if (tbl_find(&kc->by_parent, code_hash(&c->parent), (int32_t)i) == SIZE_MAX) {
            kc_err(err, err_len, "entry %s is missing from the parent table", hx);
            goto out;
        }
        if (c->has_text_key) {
            if (tbl_find(&kc->by_text, code_text(c->text_len, &c->text_hash),
                         (int32_t)i) == SIZE_MAX) {
                kc_err(err, err_len, "entry %s is missing from the text map", hx);
                goto out;
            }
            lens[keyed++] = c->text_len;
        }
        const ds4_kvchunk_entry *p = find_readable(kc, &c->parent);
        if (!p) continue;
        if (!link_ok(&p->chunk, c)) {
            kc_err(err, err_len, "rule 2: entry %s starts at %u, parent %s ends at %u",
                   hx, c->start, hex8(&c->parent, ha), p->chunk.end);
            goto out;
        }
        if (p->chunk.last_use < c->last_use) {
            kc_err(err, err_len, "rule 6: entry %s last_use %llu is newer than "
                   "its parent %s at %llu", hx, (unsigned long long)c->last_use,
                   hex8(&c->parent, ha), (unsigned long long)p->chunk.last_use);
            goto out;
        }
    }
    if (kc->by_parent.used != readable || kc->by_text.used != keyed) {
        kc_err(err, err_len, "parent table %zu / %zu, text map %zu / %zu",
               kc->by_parent.used, readable, kc->by_text.used, keyed);
        goto out;
    }
    if (chunk_bytes != kc->chunk_bytes || head_bytes != kc->head_bytes ||
        heads != kc->n_heads || foreign != kc->n_foreign) {
        kc_err(err, err_len, "totals differ from the entries");
        goto out;
    }
    qsort(lens, keyed, sizeof(*lens), cmp_u64);
    size_t k = 0;
    for (size_t i = 0; i < keyed; k++) {
        size_t run = 1;
        while (i + run < keyed && lens[i + run] == lens[i]) run++;
        if (k >= kc->n_klen || kc->klen[k].len != lens[i] || kc->klen[k].count != run) {
            kc_err(err, err_len, "key length %llu is counted wrong",
                   (unsigned long long)lens[i]);
            goto out;
        }
        i += run;
    }
    if (k != kc->n_klen) {
        kc_err(err, err_len, "key lengths hold %zu values, the entries %zu",
               kc->n_klen, k);
        goto out;
    }
    ok = true;
out:
    free(lens);
    return ok;
}

/* ---- public: live chain ---- */

ds4_kvchunk_chain *ds4_kvchunk_chain_new(void) {
    return kc_xcalloc(1, sizeof(ds4_kvchunk_chain));
}

void ds4_kvchunk_chain_free(ds4_kvchunk_chain *ch) {
    if (!ch) return;
    free(ch->cp);
    free(ch->ids);
    free(ch);
}

void ds4_kvchunk_chain_reset(ds4_kvchunk_chain *ch) {
    ch->n_cp = 0;
    ch->n_ids = 0;
}

size_t ds4_kvchunk_chain_len(const ds4_kvchunk_chain *ch) {
    return ch->n_cp;
}

ds4_kvchunk_checkpoint ds4_kvchunk_chain_at(const ds4_kvchunk_chain *ch, size_t i) {
    if (i >= ch->n_cp) kc_die("chain index out of range");
    return ch->cp[i];
}

const int *ds4_kvchunk_chain_ids(const ds4_kvchunk_chain *ch, uint32_t *n_out) {
    *n_out = (uint32_t)ch->n_ids;
    return ch->ids;
}

static void chain_push(ds4_kvchunk_chain *ch, const ds4_kvchunk_hash *hash,
                       const int *ids, uint32_t start, uint32_t end) {
    if (ch->n_ids != start) kc_die("chain push off its tip");
    ch->cp = kc_grow(ch->cp, &ch->cap_cp, ch->n_cp + 1, sizeof(*ch->cp));
    ch->cp[ch->n_cp].hash = *hash;
    ch->cp[ch->n_cp].end = end;
    ch->n_cp++;
    ch->ids = kc_grow(ch->ids, &ch->cap_ids, end, sizeof(*ch->ids));
    memcpy(ch->ids + start, ids, (size_t)(end - start) * sizeof(*ch->ids));
    ch->n_ids = end;
}

bool ds4_kvchunk_chain_check(const ds4_kvchunk *kc, const ds4_kvchunk_chain *ch,
                             char *err, size_t err_len) {
    char ha[KC_HEX];
    ds4_kvchunk_hash prev = kc->root;
    uint32_t prev_end = 0;
    for (size_t i = 0; i < ch->n_cp; i++) {
        const ds4_kvchunk_checkpoint *cp = &ch->cp[i];
        const ds4_kvchunk_entry *e = find_readable(kc, &cp->hash);
        if (!e) {
            kc_err(err, err_len, "chain checkpoint %zu (%s) is not a readable entry",
                   i, hex8(&cp->hash, ha));
            return false;
        }
        if (e->chunk.start != prev_end || e->chunk.end != cp->end ||
            !hash_eq(&e->chunk.parent, &prev) || cp->end > ch->n_ids) {
            kc_err(err, err_len, "chain checkpoint %zu (%s) does not continue the chain",
                   i, hex8(&cp->hash, ha));
            return false;
        }
        ds4_kvchunk_hash h;
        token_hash(kc, &prev, ch->ids + prev_end, cp->end - prev_end, &h);
        if (!hash_eq(&h, &cp->hash)) {
            kc_err(err, err_len, "chain checkpoint %zu (%s) is not the hash of its ids",
                   i, hex8(&cp->hash, ha));
            return false;
        }
        prev = cp->hash;
        prev_end = cp->end;
    }
    if (ch->n_ids != prev_end) {
        kc_err(err, err_len, "chain holds %zu ids, its tip is at %u", ch->n_ids, prev_end);
        return false;
    }
    return true;
}

/* ---- public: save ---- */

typedef struct {
    size_t n_keep;
    uint32_t tip;
    ds4_kvchunk_hash parent;
} kc_base;

/* Rule 4: keep the checkpoints at or below the common prefix of the chain's
 * ids and tokens, up to the first one that is no longer readable. */
static kc_base derive_base(const ds4_kvchunk *kc, const ds4_kvchunk_chain *ch,
                           const int *tokens, uint32_t n_tokens) {
    size_t lim = ch->n_ids < n_tokens ? ch->n_ids : n_tokens;
    size_t common = 0;
    while (common < lim && ch->ids[common] == tokens[common]) common++;
    kc_base b;
    b.n_keep = 0;
    while (b.n_keep < ch->n_cp && ch->cp[b.n_keep].end <= common &&
           find_readable(kc, &ch->cp[b.n_keep].hash)) {
        b.n_keep++;
    }
    b.tip = b.n_keep ? ch->cp[b.n_keep - 1].end : 0;
    b.parent = b.n_keep ? ch->cp[b.n_keep - 1].hash : kc->root;
    return b;
}

ds4_kvchunk_status ds4_kvchunk_plan_save(const ds4_kvchunk *kc,
                                         const ds4_kvchunk_chain *ch,
                                         const int *tokens, uint32_t n_tokens,
                                         uint32_t p, ds4_kvchunk_save_plan *out,
                                         char *err, size_t err_len) {
    char ha[KC_HEX];
    memset(out, 0, sizeof(*out));
    if (p > n_tokens) {
        kc_err(err, err_len, "save at %u is past the %u tokens", p, n_tokens);
        return DS4_KVCHUNK_ERR_POSITION;
    }
    kc_base b = derive_base(kc, ch, tokens, n_tokens);
    if (p == 0 || p < b.tip) {
        kc_err(err, err_len, "save at %u is below the chain tip %u or at 0", p, b.tip);
        return DS4_KVCHUNK_ERR_POSITION;
    }
    out->start = b.tip;
    out->end = p;
    out->parent = b.parent;
    out->n_keep = b.n_keep;
    if (p == b.tip) {
        out->kind = DS4_KVCHUNK_SAVE_SAME;
        out->hash = b.parent;
        return DS4_KVCHUNK_OK;
    }
    token_hash(kc, &b.parent, tokens + b.tip, p - b.tip, &out->hash);
    const ds4_kvchunk_entry *e = find_readable(kc, &out->hash);
    if (!e) {
        out->kind = DS4_KVCHUNK_SAVE_NEW;
        return DS4_KVCHUNK_OK;
    }
    if (e->chunk.start != b.tip || e->chunk.end != p ||
        !hash_eq(&e->chunk.parent, &b.parent)) {
        kc_err(err, err_len, "hash %s exists with range [%u, %u), the plan is [%u, %u)",
               hex8(&out->hash, ha), e->chunk.start, e->chunk.end, b.tip, p);
        return DS4_KVCHUNK_ERR_DUPLICATE;
    }
    out->kind = DS4_KVCHUNK_SAVE_EXISTS;
    return DS4_KVCHUNK_OK;
}

static bool plan_eq(const ds4_kvchunk_save_plan *a, const ds4_kvchunk_save_plan *b) {
    return a->kind == b->kind && a->start == b->start && a->end == b->end &&
           a->n_keep == b->n_keep && hash_eq(&a->parent, &b->parent) &&
           hash_eq(&a->hash, &b->hash);
}

ds4_kvchunk_status ds4_kvchunk_commit_save(ds4_kvchunk *kc,
                                           ds4_kvchunk_chain *ch,
                                           const int *tokens, uint32_t n_tokens,
                                           const ds4_kvchunk_save_plan *sp,
                                           const ds4_kvchunk_chunk_facts *facts,
                                           uint64_t clock,
                                           char *err, size_t err_len) {
    char ha[KC_HEX];
    ds4_kvchunk_save_plan now;
    ds4_kvchunk_status st = ds4_kvchunk_plan_save(kc, ch, tokens, n_tokens, sp->end,
                                                  &now, err, err_len);
    if (st != DS4_KVCHUNK_OK) return st;
    if (!plan_eq(&now, sp)) {
        kc_err(err, err_len, "plan for %s at %u no longer matches the chain, "
               "the tokens or the index", hex8(&sp->hash, ha), sp->end);
        return DS4_KVCHUNK_ERR_STALE_PLAN;
    }
    if (sp->kind == DS4_KVCHUNK_SAVE_NEW) {
        if (!facts) {
            kc_err(err, err_len, "commit of new chunk %s needs its facts",
                   hex8(&sp->hash, ha));
            return DS4_KVCHUNK_ERR_RANGE;
        }
        ds4_kvchunk_entry e;
        memset(&e, 0, sizeof(e));
        ds4_kvchunk_chunk c;
        memset(&c, 0, sizeof(c));
        c.hash = sp->hash;
        c.parent = sp->parent;
        c.start = sp->start;
        c.end = sp->end;
        c.start_cursor = facts->start_cursor;
        c.end_cursor = facts->end_cursor;
        c.has_text_key = facts->has_text_key;
        c.text_len = facts->text_len;
        c.text_hash = facts->text_hash;
        c.bytes = facts->bytes;
        c.last_use = clock;
        e.chunk = chunk_normal(&c);
        st = validate_links(kc, &e.chunk, err, err_len);
        if (st != DS4_KVCHUNK_OK) return st;
        /* derive_base kept the parent only if it is readable. */
        const ds4_kvchunk_entry *p = sp->start ? find_readable(kc, &sp->parent) : NULL;
        if (p && p->chunk.last_use < clock) {
            kc_err(err, err_len, "rule 6: parent of %s is at %llu, the clock at %llu; "
                   "touch the chain before the write", hex8(&sp->hash, ha),
                   (unsigned long long)p->chunk.last_use, (unsigned long long)clock);
            return DS4_KVCHUNK_ERR_CLOCK;
        }
        if (newest_child(kc, &sp->hash) > clock) {
            kc_err(err, err_len, "rule 6: chunk %s already has a child newer than the "
                   "clock %llu; use the touch plan's clock", hex8(&sp->hash, ha),
                   (unsigned long long)clock);
            return DS4_KVCHUNK_ERR_CLOCK;
        }
        /* The rename replaced a foreign file of the same name; its head file
         * is untouched and stays with the name. */
        int32_t old = find_idx(kc, &sp->hash);
        if (old >= 0) {
            e.head = kc->e[old].head;
            entry_delete(kc, old);
        }
        entry_append(kc, &e);
    }
    ch->n_cp = sp->n_keep;
    ch->n_ids = sp->start;
    if (sp->kind != DS4_KVCHUNK_SAVE_SAME) {
        chain_push(ch, &sp->hash, tokens + sp->start, sp->start, sp->end);
    }
    return DS4_KVCHUNK_OK;
}

/* End of the nearest readable head at or before the entry h, walking the
 * index (I8); 0 when there is none. */
static uint32_t last_head_end(const ds4_kvchunk *kc, const ds4_kvchunk_hash *h) {
    for (size_t steps = 0; steps <= kc->n; steps++) {
        const ds4_kvchunk_entry *e = find_readable(kc, h);
        if (!e) return 0;
        if (head_readable(e)) return e->chunk.end;
        if (e->chunk.start == 0) return 0;
        h = &e->chunk.parent;
    }
    kc_die("cycle in parent links");
    return 0;
}

bool ds4_kvchunk_want_head(const ds4_kvchunk *kc, const ds4_kvchunk_save_plan *sp,
                           ds4_kvchunk_trigger trigger, uint64_t head_bytes,
                           uint64_t row_bytes_per_token) {
    int32_t idx = find_idx(kc, &sp->hash);
    if (idx >= 0 && head_readable(&kc->e[idx])) return false;
    switch (trigger) {
    case DS4_KVCHUNK_TRIGGER_SYSTEM_END:
    case DS4_KVCHUNK_TRIGGER_EVICT:
    case DS4_KVCHUNK_TRIGGER_SHUTDOWN:
        return true;
    case DS4_KVCHUNK_TRIGGER_PREFILL_CUT:
    case DS4_KVCHUNK_TRIGGER_TURN_END:
        break;
    }
    uint32_t last;
    if (sp->kind == DS4_KVCHUNK_SAVE_NEW) {
        last = sp->start ? last_head_end(kc, &sp->parent) : 0;
    } else {
        last = last_head_end(kc, &sp->hash);
    }
    return (uint64_t)(sp->end - last) * row_bytes_per_token >= head_bytes;
}

/* ---- public: lookup ---- */

static int cand_cmp(const void *pa, const void *pb) {
    const ds4_kvchunk_candidate *a = pa, *b = pb;
    if (a->head_end != b->head_end) return a->head_end > b->head_end ? -1 : 1;
    if (a->text_len != b->text_len) return a->text_len > b->text_len ? -1 : 1;
    if (a->last_use != b->last_use) return a->last_use > b->last_use ? -1 : 1;
    return memcmp(a->path[a->n_path - 1].b, b->path[b->n_path - 1].b,
                  DS4_KVCHUNK_HASH_BYTES);
}

static void cand_free(ds4_kvchunk_candidate *c) {
    free(c->path);
    c->path = NULL;
}

void ds4_kvchunk_lookup(const ds4_kvchunk *kc, const ds4_kvchunk_text_key *keys,
                        size_t n_keys, ds4_kvchunk_candidates *out) {
    size_t cap = 0;
    out->c = NULL;
    out->n = 0;
    for (size_t k = 0; k < n_keys; k++) {
        uint64_t code = code_text(keys[k].text_len, &keys[k].digest);
        const kc_table *t = &kc->by_text;
        for (size_t i = tbl_first(t, code); i != SIZE_MAX; i = tbl_next(t, code, i)) {
            const ds4_kvchunk_chunk *m = &kc->e[t->s[i].idx].chunk;
            if (m->text_len != keys[k].text_len ||
                !hash_eq(&m->text_hash, &keys[k].digest)) {
                continue;
            }
            int32_t *v;
            size_t n;
            if (!walk(kc, &m->hash, &v, &n)) continue;
            out->c = kc_grow(out->c, &cap, out->n + 1, sizeof(*out->c));
            ds4_kvchunk_candidate *c = &out->c[out->n++];
            memset(c, 0, sizeof(*c));
            c->path = kc_xmalloc(n * sizeof(*c->path));
            c->n_path = n;
            for (size_t j = 0; j < n; j++) c->path[j] = kc->e[v[j]].chunk.hash;
            for (size_t j = n; j > 0; j--) {
                if (head_readable(&kc->e[v[j - 1]])) {
                    c->n_load = j;
                    c->head_end = kc->e[v[j - 1]].chunk.end;
                    break;
                }
            }
            c->match_end = m->end;
            c->text_len = m->text_len;
            c->last_use = m->last_use;
            free(v);
        }
    }
    if (out->n) qsort(out->c, out->n, sizeof(*out->c), cand_cmp);
    /* A key given twice gives the same candidate twice; the order is total,
     * so the copies are adjacent. */
    size_t w = 0;
    for (size_t r = 0; r < out->n; r++) {
        if (w && cand_cmp(&out->c[w - 1], &out->c[r]) == 0) {
            cand_free(&out->c[r]);
            continue;
        }
        out->c[w++] = out->c[r];
    }
    out->n = w;
}

void ds4_kvchunk_candidates_free(ds4_kvchunk_candidates *cs) {
    for (size_t i = 0; i < cs->n; i++) cand_free(&cs->c[i]);
    free(cs->c);
    cs->c = NULL;
    cs->n = 0;
}

/* The candidate's path is still the complete chain of its match. */
static bool cand_walk(const ds4_kvchunk *kc, const ds4_kvchunk_candidate *c,
                      int32_t **v, size_t *n) {
    if (!c->n_path) {
        *v = NULL;
        *n = 0;
        return false;
    }
    if (!walk(kc, &c->path[c->n_path - 1], v, n)) return false;
    bool same = *n == c->n_path;
    for (size_t i = 0; same && i < *n; i++) {
        same = hash_eq(&kc->e[(*v)[i]].chunk.hash, &c->path[i]);
    }
    if (same) return true;
    free(*v);
    *v = NULL;
    *n = 0;
    return false;
}

ds4_kvchunk_status ds4_kvchunk_chain_adopt(const ds4_kvchunk *kc,
                                           ds4_kvchunk_chain *ch,
                                           const ds4_kvchunk_candidate *c,
                                           const int *ids, uint32_t n_ids,
                                           char *err, size_t err_len) {
    char ha[KC_HEX];
    if (n_ids != c->match_end) {
        kc_err(err, err_len, "adopt got %u ids, the match ends at %u",
               n_ids, c->match_end);
        return DS4_KVCHUNK_ERR_RANGE;
    }
    int32_t *v;
    size_t n;
    if (!cand_walk(kc, c, &v, &n)) {
        kc_err(err, err_len, "candidate chain is no longer complete");
        return DS4_KVCHUNK_ERR_INCOMPLETE;
    }
    ds4_kvchunk_hash prev = kc->root;
    for (size_t i = 0; i < n; i++) {
        const ds4_kvchunk_chunk *e = &kc->e[v[i]].chunk;
        ds4_kvchunk_hash h;
        token_hash(kc, &prev, ids + e->start, e->end - e->start, &h);
        if (!hash_eq(&h, &e->hash)) {
            kc_err(err, err_len, "loaded ids of [%u, %u) do not give chunk %s",
                   e->start, e->end, hex8(&e->hash, ha));
            free(v);
            return DS4_KVCHUNK_ERR_HASH_MISMATCH;
        }
        prev = h;
    }
    ds4_kvchunk_chain_reset(ch);
    for (size_t i = 0; i < n; i++) {
        const ds4_kvchunk_chunk *e = &kc->e[v[i]].chunk;
        chain_push(ch, &e->hash, ids + e->start, e->start, e->end);
    }
    free(v);
    return DS4_KVCHUNK_OK;
}

/* ---- public: touch ---- */

static void touch_push(ds4_kvchunk_touch_list *tl, size_t *cap,
                       const ds4_kvchunk_hash *h, bool head) {
    tl->item = kc_grow(tl->item, cap, tl->n + 1, sizeof(*tl->item));
    tl->item[tl->n].hash = *h;
    tl->item[tl->n].head = head;
    tl->n++;
}

/* Chunks of v[0..n) root to leaf, then the head of v[head_at - 1] when
 * head_at > 0; only files older than clock. */
static void touch_path(const ds4_kvchunk *kc, const int32_t *v, size_t n,
                       size_t head_at, uint64_t clock, ds4_kvchunk_touch_list *out) {
    size_t cap = 0;
    out->item = NULL;
    out->n = 0;
    out->clock = clock;
    for (size_t i = 0; i < n; i++) {
        const ds4_kvchunk_entry *e = &kc->e[v[i]];
        if (e->chunk.last_use < clock) touch_push(out, &cap, &e->chunk.hash, false);
    }
    if (head_at) {
        const ds4_kvchunk_entry *e = &kc->e[v[head_at - 1]];
        if (head_readable(e) && e->head.last_use < clock) {
            touch_push(out, &cap, &e->chunk.hash, true);
        }
    }
}

ds4_kvchunk_status ds4_kvchunk_plan_touch_save(const ds4_kvchunk *kc,
                                               const ds4_kvchunk_save_plan *sp,
                                               uint64_t clock,
                                               ds4_kvchunk_touch_list *out) {
    int32_t *v = NULL;
    size_t n = 0;
    bool complete;
    if (sp->kind == DS4_KVCHUNK_SAVE_NEW) {
        /* A chunk saved again after the scan dropped it (a short file) can
         * have children.  After a clock step back they are newer than the
         * clock; the save takes their time, so the new file is not older
         * than its children (I7). */
        uint64_t newest = newest_child(kc, &sp->hash);
        if (newest > clock) clock = newest;
        complete = sp->start == 0 || walk(kc, &sp->parent, &v, &n);
        touch_path(kc, v, n, 0, clock, out);
    } else {
        complete = walk(kc, &sp->hash, &v, &n);
        touch_path(kc, v, n, n, clock, out);
    }
    free(v);
    return complete ? DS4_KVCHUNK_OK : DS4_KVCHUNK_ERR_INCOMPLETE;
}

ds4_kvchunk_status ds4_kvchunk_plan_touch_load(const ds4_kvchunk *kc,
                                               const ds4_kvchunk_candidate *c,
                                               uint64_t clock,
                                               ds4_kvchunk_touch_list *out) {
    int32_t *v;
    size_t n;
    bool complete = cand_walk(kc, c, &v, &n);
    touch_path(kc, v, n, n ? c->n_load : 0, clock, out);
    free(v);
    return complete ? DS4_KVCHUNK_OK : DS4_KVCHUNK_ERR_INCOMPLETE;
}

ds4_kvchunk_status ds4_kvchunk_touch_applied(ds4_kvchunk *kc,
                                             const ds4_kvchunk_touch_list *tl,
                                             size_t n_done) {
    if (n_done > tl->n) return DS4_KVCHUNK_ERR_RANGE;
    for (size_t i = 0; i < n_done; i++) {
        int32_t idx = find_idx(kc, &tl->item[i].hash);
        if (idx < 0) return DS4_KVCHUNK_ERR_NOT_FOUND;
        ds4_kvchunk_entry *e = &kc->e[idx];
        if (tl->item[i].head) {
            if (!e->head.present) return DS4_KVCHUNK_ERR_NOT_FOUND;
            e->head.last_use = tl->clock;
        } else {
            e->chunk.last_use = tl->clock;
        }
    }
    return DS4_KVCHUNK_OK;
}

void ds4_kvchunk_touch_list_free(ds4_kvchunk_touch_list *tl) {
    free(tl->item);
    tl->item = NULL;
    tl->n = 0;
}

/* ---- public: reclaim ---- */

typedef struct {
    uint64_t t;
    uint32_t end;
    int32_t idx;
    const uint8_t *hash;
} kc_order;

/* Oldest first; on a tie the largest end first, so a child goes before
 * its parent; then hash bytes, so the order is total. */
static int order_cmp(const void *pa, const void *pb) {
    const kc_order *a = pa, *b = pb;
    if (a->t != b->t) return a->t < b->t ? -1 : 1;
    if (a->end != b->end) return a->end > b->end ? -1 : 1;
    return memcmp(a->hash, b->hash, DS4_KVCHUNK_HASH_BYTES);
}

static void victim_push(ds4_kvchunk_reclaim *r, size_t *cap,
                        const ds4_kvchunk_hash *h, bool chunk) {
    r->v = kc_grow(r->v, cap, r->n + 1, sizeof(*r->v));
    r->v[r->n].hash = *h;
    r->v[r->n].chunk = chunk;
    r->n++;
}

static void protect_walk(const ds4_kvchunk *kc, const ds4_kvchunk_hash *h,
                         bool *prot) {
    for (size_t steps = 0; steps <= kc->n; steps++) {
        int32_t idx = find_idx(kc, h);
        if (idx < 0) return;
        prot[idx] = true;
        const ds4_kvchunk_chunk *c = &kc->e[idx].chunk;
        if (c->foreign || c->start == 0) return;
        h = &c->parent;
    }
    kc_die("cycle in parent links");
}

void ds4_kvchunk_plan_reclaim(const ds4_kvchunk *kc, const ds4_kvchunk_budget *b,
                              const ds4_kvchunk_chain *const *chains,
                              size_t n_chains,
                              const ds4_kvchunk_save_plan *pending,
                              ds4_kvchunk_reclaim *out) {
    size_t cap = 0;
    memset(out, 0, sizeof(*out));
    out->chunks_fit = true;
    out->heads_fit = true;
    bool *prot = kc_xcalloc(kc->n, sizeof(*prot));
    bool *gone = kc_xcalloc(kc->n, sizeof(*gone));
    kc_order *ord = kc_xmalloc(kc->n * sizeof(*ord));
    int32_t pending_idx = -1;

    for (size_t i = 0; i < n_chains; i++) {
        for (size_t j = 0; j < chains[i]->n_cp; j++) {
            int32_t idx = find_idx(kc, &chains[i]->cp[j].hash);
            if (idx >= 0) prot[idx] = true;
        }
    }
    if (pending) {
        pending_idx = find_idx(kc, &pending->hash);
        if (pending_idx >= 0) protect_walk(kc, &pending->hash, prot);
        if (pending->start) protect_walk(kc, &pending->parent, prot);
    }

    uint64_t total = kc->chunk_bytes, kept = 0;
    for (size_t i = 0; i < kc->n; i++) {
        if (prot[i]) kept += kc->e[i].chunk.bytes;
    }
    if (total + b->incoming_chunk > b->chunk_budget) {
        if (kept + b->incoming_chunk > b->chunk_budget) {
            out->chunks_fit = false;
        } else {
            size_t n = 0;
            for (size_t i = 0; i < kc->n; i++) {
                if (prot[i]) continue;
                const ds4_kvchunk_chunk *c = &kc->e[i].chunk;
                ord[n].t = c->last_use;
                ord[n].end = c->end;
                ord[n].idx = (int32_t)i;
                ord[n].hash = c->hash.b;
                n++;
            }
            qsort(ord, n, sizeof(*ord), order_cmp);
            for (size_t i = 0; i < n && total + b->incoming_chunk > b->chunk_budget; i++) {
                const ds4_kvchunk_chunk *c = &kc->e[ord[i].idx].chunk;
                gone[ord[i].idx] = true;
                total -= c->bytes;
                victim_push(out, &cap, &c->hash, true);
            }
        }
    }

    uint64_t htotal = kc->head_bytes, hkept = 0;
    for (size_t i = 0; i < kc->n; i++) {
        const ds4_kvchunk_entry *e = &kc->e[i];
        if (!e->head.present) continue;
        if (gone[i]) htotal -= e->head.bytes;
        else if ((int32_t)i == pending_idx) hkept += e->head.bytes;
    }
    if (htotal + b->incoming_head > b->head_budget) {
        if (hkept + b->incoming_head > b->head_budget) {
            out->heads_fit = false;
        } else {
            size_t n = 0;
            for (size_t i = 0; i < kc->n; i++) {
                const ds4_kvchunk_entry *e = &kc->e[i];
                if (!e->head.present || gone[i] || (int32_t)i == pending_idx) continue;
                ord[n].t = e->head.last_use;
                ord[n].end = e->chunk.end;
                ord[n].idx = (int32_t)i;
                ord[n].hash = e->chunk.hash.b;
                n++;
            }
            qsort(ord, n, sizeof(*ord), order_cmp);
            for (size_t i = 0; i < n && htotal + b->incoming_head > b->head_budget; i++) {
                const ds4_kvchunk_entry *e = &kc->e[ord[i].idx];
                htotal -= e->head.bytes;
                victim_push(out, &cap, &e->chunk.hash, false);
            }
        }
    }

    /* I7: with rule 6 a child sorts before its parent, so a parent goes only
     * with all its children.  Count the victims for which that failed. */
    for (size_t i = 0; i < kc->n; i++) {
        if (!gone[i] || kc->e[i].chunk.foreign) continue;
        const ds4_kvchunk_hash *h = &kc->e[i].chunk.hash;
        uint64_t code = code_hash(h);
        const kc_table *t = &kc->by_parent;
        for (size_t s = tbl_first(t, code); s != SIZE_MAX; s = tbl_next(t, code, s)) {
            int32_t child = t->s[s].idx;
            if (hash_eq(&kc->e[child].chunk.parent, h) && !gone[child]) {
                out->stranded++;
                break;
            }
        }
    }
    free(ord);
    free(gone);
    free(prot);
}

void ds4_kvchunk_reclaim_free(ds4_kvchunk_reclaim *r) {
    free(r->v);
    r->v = NULL;
    r->n = 0;
}
