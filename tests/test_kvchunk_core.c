/* Tests of the policy core of the disk KV chunk store (ds4_kvchunk.c).
 *
 * Plain C: no GPU, no model, no files.  A deterministic stand-in replaces
 * SHA-256.  Test 8 runs random operations against an in-memory model of the
 * KV directory and checks every property against that model, not against
 * the module's own view.  Test 9 drives each kind of token-list change.
 * Tests 8b to 8d add what test 8 cannot reach: a hostile directory (bad
 * links in any order, duplicate hashes and text keys, a clock that breaks
 * rule 6), reclaim over such a directory, and commits without the touch.
 *
 *   test_kvchunk_core                    unit tests, 8b-8d, test 9, test 8 (fixed seeds)
 *   test_kvchunk_core --seed N --iters N test 8 with one seed
 *   test_kvchunk_core --hostile-only     tests 8b to 8d alone */

#include "ds4_kvchunk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

#define OK DS4_KVCHUNK_OK
#define NEW DS4_KVCHUNK_SAVE_NEW
#define SAME DS4_KVCHUNK_SAVE_SAME
#define EXISTS DS4_KVCHUNK_SAVE_EXISTS

static char err[256];

/* ---- stand-in hash and helpers ---- */

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static void put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static uint64_t fnv(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

/* Four FNV-1a lanes with a final mix: deterministic, not cryptographic. */
static void test_hash(void *ud, const uint8_t prev[DS4_KVCHUNK_HASH_BYTES],
                      const uint8_t *bytes, size_t len,
                      uint8_t out[DS4_KVCHUNK_HASH_BYTES]) {
    (void)ud;
    uint8_t lb[8];
    put64(lb, (uint64_t)len);
    for (int lane = 0; lane < 4; lane++) {
        uint64_t h = 0xcbf29ce484222325ull ^ mix64((uint64_t)lane + 1);
        h = fnv(h, prev, DS4_KVCHUNK_HASH_BYTES);
        h = fnv(h, lb, sizeof(lb));
        h = fnv(h, bytes, len);
        put64(out + 8 * lane, mix64(h));
    }
}

static ds4_kvchunk_hash hnum(uint64_t n) {
    ds4_kvchunk_hash h;
    for (int lane = 0; lane < 4; lane++) {
        put64(h.b + 8 * lane, mix64(n * 4 + (uint64_t)lane + 0x51));
    }
    return h;
}

static ds4_kvchunk_hash root_h(void) { return hnum(0x900d); }
static ds4_kvchunk_hash other_root(void) { return hnum(0x900e); }

static bool heq(const ds4_kvchunk_hash *a, const ds4_kvchunk_hash *b) {
    return memcmp(a->b, b->b, DS4_KVCHUNK_HASH_BYTES) == 0;
}

static bool hval(ds4_kvchunk_hash a, ds4_kvchunk_hash b) { return heq(&a, &b); }

/* The design's token hash, computed without the module: LE32 ids. */
static ds4_kvchunk_hash ids_hash(const ds4_kvchunk_hash *prev, const int *ids,
                                 size_t n) {
    uint8_t *buf = malloc(n * 4 + 1);
    for (size_t i = 0; i < n; i++) {
        uint32_t v = (uint32_t)ids[i];
        for (int k = 0; k < 4; k++) buf[4 * i + (size_t)k] = (uint8_t)(v >> (8 * k));
    }
    ds4_kvchunk_hash out;
    test_hash(NULL, prev->b, buf, n * 4, out.b);
    free(buf);
    return out;
}

/* Text keys in tests 8 and 9: the text of tokens[0, len) is the tokens. */
static ds4_kvchunk_hash text_digest(const int *tok, uint64_t len) {
    ds4_kvchunk_hash salt = hnum(0x7e7);
    return ids_hash(&salt, tok, (size_t)len);
}

static ds4_kvchunk_cursor cur(uint32_t pos) {
    ds4_kvchunk_cursor c;
    memset(&c, 0, sizeof(c));
    put64(c.b, pos);
    c.b[8] = 0xc5;
    return c;
}

/* Synthetic text key for the index tests. */
static ds4_kvchunk_hash skey(uint64_t len, int variant) {
    return hnum(0x10000 + len * 16 + (uint64_t)variant);
}

static ds4_kvchunk_text_key tkey(uint64_t len, int variant) {
    ds4_kvchunk_text_key k;
    k.text_len = len;
    k.digest = skey(len, variant);
    return k;
}

/* A readable chunk with a synthetic hash. */
static ds4_kvchunk_chunk mk(uint64_t id, ds4_kvchunk_hash parent, uint32_t start,
                            uint32_t end, uint64_t key_len, uint64_t t) {
    ds4_kvchunk_chunk c;
    memset(&c, 0, sizeof(c));
    c.hash = hnum(id);
    c.parent = parent;
    c.start = start;
    c.end = end;
    c.start_cursor = cur(start);
    c.end_cursor = cur(end);
    c.has_text_key = key_len != 0;
    c.text_len = key_len;
    if (key_len) c.text_hash = skey(key_len, 0);
    c.bytes = 100 + 10ull * (end > start ? end - start : 0);
    c.last_use = t;
    return c;
}

/* A readable chunk named by the token hash of tok[start, end). */
static ds4_kvchunk_chunk real(const int *tok, uint32_t start, uint32_t end,
                              const ds4_kvchunk_hash *parent, uint64_t t) {
    ds4_kvchunk_chunk c = mk(0, *parent, start, end, 0, t);
    c.hash = ids_hash(parent, tok + start, end - start);
    c.bytes = 100;
    return c;
}

static ds4_kvchunk_chunk foreign(uint64_t id, uint64_t bytes, uint64_t t) {
    ds4_kvchunk_chunk c;
    memset(&c, 0, sizeof(c));
    c.hash = hnum(id);
    c.foreign = true;
    c.bytes = bytes;
    c.last_use = t;
    return c;
}

static ds4_kvchunk *mkkc(void) {
    ds4_kvchunk_hash r = root_h();
    return ds4_kvchunk_new(&r, test_hash, NULL);
}

static ds4_kvchunk_status add(ds4_kvchunk *kc, const ds4_kvchunk_chunk *c) {
    return ds4_kvchunk_add(kc, c, c->bytes, err, sizeof(err));
}

static ds4_kvchunk_status head(ds4_kvchunk *kc, const ds4_kvchunk_hash *h,
                               uint64_t bytes, uint64_t t) {
    ds4_kvchunk_head hd = {true, false, bytes, t};
    return ds4_kvchunk_set_head(kc, h, &hd, bytes, err, sizeof(err));
}

static bool ok_check(const ds4_kvchunk *kc) {
    bool ok = ds4_kvchunk_check(kc, err, sizeof(err));
    if (!ok) fprintf(stderr, "  check: %s\n", err);
    return ok;
}

static int *seq(uint32_t n, int base) {
    int *t = malloc((n ? n : 1) * sizeof(*t));
    for (uint32_t i = 0; i < n; i++) t[i] = base + (int)i;
    return t;
}

static ds4_kvchunk_chunk_facts facts_for(const int *tok, uint32_t start,
                                         uint32_t end, bool key) {
    ds4_kvchunk_chunk_facts f;
    memset(&f, 0, sizeof(f));
    f.start_cursor = cur(start);
    f.end_cursor = cur(end);
    f.has_text_key = key;
    if (key) {
        f.text_len = end;
        f.text_hash = text_digest(tok, end);
    }
    f.bytes = 100 + 10ull * (end - start);
    return f;
}

/* Plan, touch and commit one save that succeeds on disk. */
static ds4_kvchunk_status do_save(ds4_kvchunk *kc, ds4_kvchunk_chain *ch,
                                  const int *tok, uint32_t n, uint32_t p, bool key,
                                  uint64_t clock, ds4_kvchunk_save_plan *out) {
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_status st = ds4_kvchunk_plan_save(kc, ch, tok, n, p, &sp, err, sizeof(err));
    if (out) *out = sp;
    if (st != OK) return st;
    ds4_kvchunk_touch_list tl;
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, clock, &tl) == OK);
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, tl.n) == OK);
    ds4_kvchunk_chunk_facts f = facts_for(tok, sp.start, sp.end, key);
    st = ds4_kvchunk_commit_save(kc, ch, tok, n, &sp, &f, tl.clock, err, sizeof(err));
    ds4_kvchunk_touch_list_free(&tl);
    return st;
}

static ds4_kvchunk_hash tip_of(const ds4_kvchunk_chain *ch) {
    return ds4_kvchunk_chain_at(ch, ds4_kvchunk_chain_len(ch) - 1).hash;
}

/* A chain that names existing entries: EXISTS saves at each cut. */
static void follow(ds4_kvchunk *kc, ds4_kvchunk_chain *ch, const int *tok,
                   uint32_t n, const uint32_t *cuts, size_t n_cuts) {
    for (size_t i = 0; i < n_cuts; i++) {
        ds4_kvchunk_save_plan sp;
        CHECK(ds4_kvchunk_plan_save(kc, ch, tok, n, cuts[i], &sp, err, sizeof(err)) == OK);
        CHECK(sp.kind == EXISTS);
        CHECK(ds4_kvchunk_commit_save(kc, ch, tok, n, &sp, NULL, 0, err, sizeof(err)) == OK);
    }
}

/* ---- unit tests: index ---- */

static void test_add_and_get(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk a = mk(1, root, 0, 10, 10, 100);
    ds4_kvchunk_chunk b = mk(2, a.hash, 10, 25, 0, 90);
    ds4_kvchunk_chunk c = mk(3, b.hash, 25, 40, 40, 80);
    ds4_kvchunk_entry e;
    ds4_kvchunk_stats st;

    CHECK(add(kc, &a) == OK);
    ds4_kvchunk_chunk again = a;
    again.last_use = 500;
    CHECK(add(kc, &again) == OK);               /* the same file: a no-op */
    CHECK(ds4_kvchunk_get(kc, &a.hash, &e) && e.chunk.last_use == 100);
    CHECK(add(kc, &b) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 2 && st.keyless == 1 && st.keyless_leaves == 1);
    CHECK(add(kc, &c) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 3 && st.foreign == 0 && st.heads == 0);
    CHECK(st.chunk_bytes == a.bytes + b.bytes + c.bytes && st.head_bytes == 0);
    CHECK(st.keyless == 1 && st.keyless_leaves == 0);  /* b is reached through c */
    CHECK(ds4_kvchunk_get(kc, &b.hash, &e));
    CHECK(e.chunk.start == 10 && e.chunk.end == 25 && heq(&e.chunk.parent, &a.hash));
    CHECK(e.chunk.last_use == 90 && !e.chunk.has_text_key && !e.head.present);
    ds4_kvchunk_hash none = hnum(99);
    CHECK(!ds4_kvchunk_get(kc, &none, &e));
    CHECK(ok_check(kc));
    ds4_kvchunk_free(kc);
}

static void test_add_rejects(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk a = mk(1, root, 0, 10, 10, 100);
    ds4_kvchunk_chunk x;
    ds4_kvchunk_entry e;
    ds4_kvchunk_stats st;
    CHECK(add(kc, &a) == OK);

    x = mk(5, root, 10, 10, 0, 1);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_RANGE);           /* empty range */
    x = mk(5, root, 4, 10, 0, 1);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_RANGE);           /* root link off 0 */
    x = mk(5, hnum(5), 10, 20, 0, 1);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_RANGE);           /* its own parent */

    x = a;
    x.text_len = 11;
    x.text_hash = skey(11, 0);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_DUPLICATE);       /* rule 1 */
    x = a;
    x.end_cursor = cur(11);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_DUPLICATE);

    x = mk(6, a.hash, 10, 20, 0, 1);
    CHECK(ds4_kvchunk_add(kc, &x, x.bytes + 1, err, sizeof(err)) == DS4_KVCHUNK_ERR_SHORT_FILE);
    CHECK(strstr(err, "bytes") != NULL);
    CHECK(ds4_kvchunk_add(kc, &x, x.bytes - 1, err, sizeof(err)) == DS4_KVCHUNK_ERR_SHORT_FILE);

    x = mk(7, a.hash, 11, 20, 0, 1);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_PARENT_MISMATCH);  /* start != parent end */
    x = mk(7, a.hash, 10, 20, 0, 1);
    x.start_cursor = cur(9);
    CHECK(add(kc, &x) == DS4_KVCHUNK_ERR_PARENT_MISMATCH);  /* cursor differs */
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 1);
    CHECK(ok_check(kc));

    /* The later of a mismatched pair is rejected, in either order. */
    ds4_kvchunk_chunk child = mk(2, a.hash, 10, 20, 20, 50);
    ds4_kvchunk_chunk bad = mk(1, root, 0, 12, 12, 60);    /* a's name, ends at 12 */
    ds4_kvchunk *k2 = mkkc();
    CHECK(add(k2, &child) == OK);
    CHECK(add(k2, &bad) == DS4_KVCHUNK_ERR_PARENT_MISMATCH);
    CHECK(ds4_kvchunk_get(k2, &child.hash, &e) && !ds4_kvchunk_get(k2, &a.hash, &e));
    CHECK(add(k2, &a) == OK);
    CHECK(ds4_kvchunk_chain_complete(k2, &child.hash));
    CHECK(ok_check(k2));
    ds4_kvchunk *k3 = mkkc();
    CHECK(add(k3, &bad) == OK);
    CHECK(add(k3, &child) == DS4_KVCHUNK_ERR_PARENT_MISMATCH);
    CHECK(ok_check(k3));

    /* A foreign file: only its name, size and mtime count. */
    ds4_kvchunk_chunk f = foreign(50, 77, 5);
    f.start = 3;
    f.end = 1;
    f.has_text_key = true;
    f.text_len = 9;
    CHECK(ds4_kvchunk_add(kc, &f, 0, err, sizeof(err)) == OK);  /* no header, no size check */
    CHECK(ds4_kvchunk_get(kc, &f.hash, &e));
    CHECK(e.chunk.foreign && e.chunk.start == 0 && e.chunk.end == 0);
    CHECK(!e.chunk.has_text_key && e.chunk.bytes == 77 && e.chunk.last_use == 5);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 2 && st.foreign == 1 && st.chunk_bytes == a.bytes + 77);
    CHECK(st.keyless == 0);
    size_t n;
    uint64_t *lens = ds4_kvchunk_key_lengths(kc, 100, &n);
    CHECK(n == 1 && lens[0] == 10);
    free(lens);
    /* A foreign parent is not checked; the child's chain is broken. */
    x = mk(51, f.hash, 5, 9, 9, 4);
    CHECK(add(kc, &x) == OK);
    CHECK(!ds4_kvchunk_chain_complete(kc, &x.hash));
    CHECK(ok_check(kc));
    ds4_kvchunk_free(k3);
    ds4_kvchunk_free(k2);
    ds4_kvchunk_free(kc);
}

static void test_heads(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk a = mk(1, root, 0, 10, 10, 100);
    ds4_kvchunk_hash missing = hnum(9);
    ds4_kvchunk_entry e;
    ds4_kvchunk_stats st;
    CHECK(add(kc, &a) == OK);

    CHECK(head(kc, &missing, 50, 1) == DS4_KVCHUNK_ERR_NOT_FOUND);
    ds4_kvchunk_head none = {false, false, 0, 0};
    CHECK(ds4_kvchunk_set_head(kc, &a.hash, &none, 0, err, sizeof(err)) == DS4_KVCHUNK_ERR_RANGE);
    ds4_kvchunk_head hd = {true, false, 50, 7};
    CHECK(ds4_kvchunk_set_head(kc, &a.hash, &hd, 49, err, sizeof(err)) == DS4_KVCHUNK_ERR_SHORT_FILE);
    CHECK(head(kc, &a.hash, 50, 7) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.heads == 1 && st.head_bytes == 50);
    CHECK(head(kc, &a.hash, 50, 9) == OK);                  /* the same file again */
    CHECK(ds4_kvchunk_get(kc, &a.hash, &e) && e.head.last_use == 7);
    CHECK(head(kc, &a.hash, 60, 9) == DS4_KVCHUNK_ERR_DUPLICATE);  /* rule 1 */
    CHECK(ds4_kvchunk_clear_head(kc, &a.hash) == OK);
    CHECK(ds4_kvchunk_clear_head(kc, &a.hash) == DS4_KVCHUNK_ERR_NOT_FOUND);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.heads == 0 && st.head_bytes == 0);

    /* A foreign head counts for space; a readable one replaces it. */
    ds4_kvchunk_head fh = {true, true, 30, 3};
    CHECK(ds4_kvchunk_set_head(kc, &a.hash, &fh, 0, err, sizeof(err)) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.heads == 1 && st.head_bytes == 30);
    CHECK(head(kc, &a.hash, 50, 8) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.heads == 1 && st.head_bytes == 50);
    CHECK(ok_check(kc));

    /* remove() takes the head with the chunk. */
    CHECK(ds4_kvchunk_remove(kc, &a.hash) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 0 && st.heads == 0 && st.head_bytes == 0 && st.chunk_bytes == 0);
    CHECK(ok_check(kc));
    ds4_kvchunk_free(kc);
}

static void test_remove_and_paths(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk c3[3] = {
        mk(1, root, 0, 10, 10, 9),
        mk(2, hnum(1), 10, 20, 0, 9),
        mk(3, hnum(2), 20, 30, 30, 9),
    };
    size_t n;
    for (int i = 0; i < 3; i++) CHECK(add(kc, &c3[i]) == OK);
    ds4_kvchunk_hash *p = ds4_kvchunk_path(kc, &c3[2].hash, &n);
    CHECK(p && n == 3);
    for (size_t i = 0; p && i < n && i < 3; i++) CHECK(heq(&p[i], &c3[i].hash));
    free(p);

    CHECK(ds4_kvchunk_remove(kc, &c3[1].hash) == OK);
    CHECK(ds4_kvchunk_remove(kc, &c3[1].hash) == DS4_KVCHUNK_ERR_NOT_FOUND);
    CHECK(!ds4_kvchunk_chain_complete(kc, &c3[2].hash));
    p = ds4_kvchunk_path(kc, &c3[2].hash, &n);
    CHECK(p == NULL && n == 0);
    CHECK(ds4_kvchunk_chain_complete(kc, &c3[0].hash));
    CHECK(ok_check(kc));
    CHECK(add(kc, &c3[1]) == OK);
    CHECK(ds4_kvchunk_chain_complete(kc, &c3[2].hash));

    /* Any order of adds gives the same index (I9). */
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int k = 0; k < 6; k++) {
        ds4_kvchunk *k2 = mkkc();
        for (int i = 0; i < 3; i++) CHECK(add(k2, &c3[perm[k][i]]) == OK);
        p = ds4_kvchunk_path(k2, &c3[2].hash, &n);
        CHECK(p && n == 3 && heq(&p[0], &c3[0].hash));
        free(p);
        CHECK(ok_check(k2));
        ds4_kvchunk_free(k2);
    }

    /* An entry of another root is valid but never complete here. */
    ds4_kvchunk_hash other = other_root();
    ds4_kvchunk *k3 = ds4_kvchunk_new(&other, test_hash, NULL);
    CHECK(add(k3, &c3[0]) == OK);
    CHECK(!ds4_kvchunk_chain_complete(k3, &c3[0].hash));
    CHECK(ok_check(k3));
    ds4_kvchunk_free(k3);
    ds4_kvchunk_free(kc);
}

static void test_key_lengths(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk e1 = mk(1, root, 0, 10, 10, 9);
    ds4_kvchunk_chunk e2 = mk(2, e1.hash, 10, 40, 40, 9);
    ds4_kvchunk_chunk e3 = mk(3, root, 0, 30, 40, 9);       /* same length, other chain */
    ds4_kvchunk_chunk e4 = mk(4, e2.hash, 40, 70, 70, 9);
    ds4_kvchunk_chunk e5 = mk(5, e4.hash, 70, 80, 0, 9);    /* keyless */
    ds4_kvchunk_chunk f = foreign(6, 10, 9);
    e3.text_hash = skey(40, 1);
    CHECK(add(kc, &e1) == OK && add(kc, &e2) == OK && add(kc, &e3) == OK);
    CHECK(add(kc, &e4) == OK && add(kc, &e5) == OK && add(kc, &f) == OK);

    size_t n;
    uint64_t *v = ds4_kvchunk_key_lengths(kc, 100, &n);
    CHECK(n == 3 && v[0] == 10 && v[1] == 40 && v[2] == 70);
    free(v);
    /* Key lengths longer than the request are left out. */
    v = ds4_kvchunk_key_lengths(kc, 69, &n);
    CHECK(n == 2 && v[0] == 10 && v[1] == 40);
    free(v);
    v = ds4_kvchunk_key_lengths(kc, 40, &n);
    CHECK(n == 2 && v[1] == 40);
    free(v);
    v = ds4_kvchunk_key_lengths(kc, 9, &n);
    CHECK(n == 0);
    free(v);

    CHECK(ds4_kvchunk_remove(kc, &e2.hash) == OK);
    v = ds4_kvchunk_key_lengths(kc, 100, &n);
    CHECK(n == 3 && v[1] == 40);                            /* e3 still has 40 */
    free(v);
    CHECK(ds4_kvchunk_remove(kc, &e3.hash) == OK);
    v = ds4_kvchunk_key_lengths(kc, 100, &n);
    CHECK(n == 2 && v[0] == 10 && v[1] == 70);
    free(v);
    CHECK(ok_check(kc));
    ds4_kvchunk_free(kc);
}

/* ---- unit tests: save ---- */

static void test_save_kinds(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    int *t = seq(120, 100);
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_entry e;
    ds4_kvchunk_stats st;
    uint32_t n_ids;

    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 100, 0, &sp, err, sizeof(err)) == DS4_KVCHUNK_ERR_POSITION);
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 100, 101, &sp, err, sizeof(err)) == DS4_KVCHUNK_ERR_POSITION);

    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 100, 40, &sp, err, sizeof(err)) == OK);
    ds4_kvchunk_hash h40 = ids_hash(&root, t, 40);
    CHECK(sp.kind == NEW && sp.start == 0 && sp.end == 40 && sp.n_keep == 0);
    CHECK(heq(&sp.parent, &root) && heq(&sp.hash, &h40));
    CHECK(ds4_kvchunk_chain_len(ch) == 0);                   /* plan is pure */
    CHECK(do_save(kc, ch, t, 100, 40, true, 10, NULL) == OK);
    CHECK(ds4_kvchunk_chain_len(ch) == 1 && ds4_kvchunk_chain_at(ch, 0).end == 40);
    CHECK(ds4_kvchunk_chain_ids(ch, &n_ids) != NULL && n_ids == 40);
    CHECK(ds4_kvchunk_get(kc, &h40, &e) && e.chunk.last_use == 10 && e.chunk.text_len == 40);
    CHECK(ds4_kvchunk_chain_check(kc, ch, err, sizeof(err)));

    /* A save at the chain's tip is that checkpoint: only a head can be added. */
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 100, 40, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == SAME && sp.start == 40 && sp.end == 40 && sp.n_keep == 1);
    CHECK(heq(&sp.hash, &h40) && heq(&sp.parent, &h40));
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 100, &sp, NULL, 10, err, sizeof(err)) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 1 && ds4_kvchunk_chain_len(ch) == 1);
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 100, 30, &sp, err, sizeof(err)) == DS4_KVCHUNK_ERR_POSITION);

    CHECK(do_save(kc, ch, t, 100, 100, true, 10, &sp) == OK);
    CHECK(sp.kind == NEW && sp.start == 40 && heq(&sp.parent, &h40));
    ds4_kvchunk_hash h100 = ids_hash(&h40, t + 40, 60);
    CHECK(hval(tip_of(ch), h100));

    /* Another chain over the same tokens and cuts finds the files. */
    CHECK(ds4_kvchunk_plan_save(kc, ch2, t, 100, 40, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == EXISTS && heq(&sp.hash, &h40));
    CHECK(ds4_kvchunk_commit_save(kc, ch2, t, 100, &sp, NULL, 10, err, sizeof(err)) == OK);
    CHECK(ds4_kvchunk_plan_save(kc, ch2, t, 100, 100, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == EXISTS && sp.start == 40 && heq(&sp.hash, &h100));
    CHECK(ds4_kvchunk_commit_save(kc, ch2, t, 100, &sp, NULL, 10, err, sizeof(err)) == OK);
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.entries == 2 && ds4_kvchunk_chain_len(ch2) == 2);
    CHECK(ds4_kvchunk_chain_check(kc, ch2, err, sizeof(err)));
    CHECK(ok_check(kc));

    /* A foreign file with the planned name is replaced by the rename. */
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    ds4_kvchunk_hash h20 = ids_hash(&root, t, 20);
    ds4_kvchunk_chunk f = foreign(0, 33, 5);
    f.hash = h20;
    CHECK(add(kc, &f) == OK);
    ds4_kvchunk_head fh = {true, true, 30, 3};
    CHECK(ds4_kvchunk_set_head(kc, &h20, &fh, 0, err, sizeof(err)) == OK);
    CHECK(do_save(kc, ch3, t, 100, 20, true, 10, &sp) == OK);
    CHECK(sp.kind == NEW);
    CHECK(ds4_kvchunk_get(kc, &h20, &e) && !e.chunk.foreign && e.chunk.end == 20);
    CHECK(e.head.present && e.head.foreign);                 /* the head file stays */
    ds4_kvchunk_stats_get(kc, &st);
    CHECK(st.foreign == 0 && st.heads == 1 && st.head_bytes == 30);
    CHECK(ok_check(kc));

    ds4_kvchunk_chain_free(ch3);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch);
    free(t);
    ds4_kvchunk_free(kc);
}

static void test_failed_write(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(300, 11000);
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_entry e;
    size_t n;

    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 300, 100, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == NEW && sp.start == 0);
    /* The write fails: no commit.  The next save covers a longer interval. */
    CHECK(do_save(kc, ch, t, 300, 200, true, 10, &sp) == OK);
    CHECK(sp.kind == NEW && sp.start == 0 && sp.end == 200 && heq(&sp.parent, &root));
    CHECK(ds4_kvchunk_chain_len(ch) == 1 && ds4_kvchunk_chain_at(ch, 0).end == 200);
    ds4_kvchunk_hash h100 = ids_hash(&root, t, 100);
    CHECK(!ds4_kvchunk_get(kc, &h100, &e));
    ds4_kvchunk_hash tip = tip_of(ch);
    ds4_kvchunk_hash *p = ds4_kvchunk_path(kc, &tip, &n);
    CHECK(p && n == 1);
    free(p);
    CHECK(ok_check(kc));
    ds4_kvchunk_chain_free(ch);
    free(t);
    ds4_kvchunk_free(kc);
}

static void test_commit_errors(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(200, 5000);
    int *u = seq(200, 5000);
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_entry e;
    CHECK(do_save(kc, ch, t, 200, 40, true, 100, NULL) == OK);
    CHECK(do_save(kc, ch, t, 200, 100, true, 100, NULL) == OK);

    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 200, 150, &sp, err, sizeof(err)) == OK);
    ds4_kvchunk_chunk_facts f = facts_for(t, sp.start, sp.end, true);
    /* The tokens changed after the plan. */
    u[50] = -1;
    CHECK(ds4_kvchunk_commit_save(kc, ch, u, 200, &sp, &f, 100, err, sizeof(err)) == DS4_KVCHUNK_ERR_STALE_PLAN);
    CHECK(ds4_kvchunk_chain_len(ch) == 2);
    /* The index changed after the plan. */
    ds4_kvchunk_hash h100 = tip_of(ch);
    CHECK(ds4_kvchunk_get(kc, &h100, &e));
    CHECK(ds4_kvchunk_remove(kc, &h100) == OK);
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, &f, 100, err, sizeof(err)) == DS4_KVCHUNK_ERR_STALE_PLAN);
    CHECK(ds4_kvchunk_add(kc, &e.chunk, e.chunk.bytes, err, sizeof(err)) == OK);
    /* NEW needs the facts of the file. */
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, NULL, 100, err, sizeof(err)) == DS4_KVCHUNK_ERR_RANGE);
    /* The parent was not touched to the commit's clock (I7). */
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, &f, 200, err, sizeof(err)) == DS4_KVCHUNK_ERR_CLOCK);
    CHECK(ds4_kvchunk_chain_len(ch) == 2);
    ds4_kvchunk_touch_list tl;
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, 200, &tl) == OK);
    CHECK(tl.clock == 200 && tl.n == 2);
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, tl.n) == OK);
    ds4_kvchunk_touch_list_free(&tl);
    /* A start cursor that does not continue the parent (I2). */
    ds4_kvchunk_chunk_facts bad = f;
    bad.start_cursor = cur(1);
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, &bad, 200, err, sizeof(err)) == DS4_KVCHUNK_ERR_PARENT_MISMATCH);
    CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, &f, 200, err, sizeof(err)) == OK);
    CHECK(ds4_kvchunk_chain_len(ch) == 3);
    CHECK(ok_check(kc));

    /* A chunk saved again after the scan dropped it, with its child still on
     * disk, after the clock stepped back: the save takes the child's time. */
    ds4_kvchunk *k2 = mkkc();
    ds4_kvchunk_chain *a = ds4_kvchunk_chain_new();
    ds4_kvchunk_chain *b = ds4_kvchunk_chain_new();
    CHECK(do_save(k2, a, t, 200, 40, true, 500, NULL) == OK);
    CHECK(do_save(k2, a, t, 200, 100, true, 500, NULL) == OK);
    ds4_kvchunk_hash h40 = ds4_kvchunk_chain_at(a, 0).hash;
    ds4_kvchunk_hash k2_100 = tip_of(a);
    CHECK(ds4_kvchunk_remove(k2, &h40) == OK);
    CHECK(ds4_kvchunk_plan_save(k2, b, t, 200, 40, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == NEW && heq(&sp.hash, &h40));
    f = facts_for(t, 0, 40, true);
    CHECK(ds4_kvchunk_commit_save(k2, b, t, 200, &sp, &f, 400, err, sizeof(err)) == DS4_KVCHUNK_ERR_CLOCK);
    CHECK(ds4_kvchunk_plan_touch_save(k2, &sp, 400, &tl) == OK);
    CHECK(tl.clock == 500 && tl.n == 0);
    CHECK(ds4_kvchunk_commit_save(k2, b, t, 200, &sp, &f, tl.clock, err, sizeof(err)) == OK);
    ds4_kvchunk_touch_list_free(&tl);
    CHECK(ds4_kvchunk_chain_complete(k2, &k2_100));
    CHECK(ok_check(k2));

    ds4_kvchunk_chain_free(b);
    ds4_kvchunk_chain_free(a);
    ds4_kvchunk_free(k2);
    ds4_kvchunk_chain_free(ch);
    free(u);
    free(t);
    ds4_kvchunk_free(kc);
}

static void test_derive(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(300, 7000);
    int *u = seq(300, 7000);
    int *v = seq(300, 9000);
    ds4_kvchunk_save_plan sp;
    uint32_t n_ids;
    CHECK(do_save(kc, ch, t, 300, 100, true, 10, NULL) == OK);
    CHECK(do_save(kc, ch, t, 300, 200, true, 10, NULL) == OK);
    CHECK(do_save(kc, ch, t, 300, 300, true, 10, NULL) == OK);

#define PLAN(tok, n, p) ds4_kvchunk_plan_save(kc, ch, (tok), (n), (p), &sp, err, sizeof(err))
    CHECK(PLAN(t, 250, 250) == OK && sp.start == 200 && sp.n_keep == 2);  /* rewind */
    CHECK(PLAN(t, 150, 150) == OK && sp.start == 100 && sp.n_keep == 1);
    CHECK(PLAN(t, 100, 100) == OK && sp.kind == SAME && sp.n_keep == 1);
    u[120] = -5;                                                /* shares 120 */
    CHECK(PLAN(u, 300, 260) == OK && sp.start == 100 && sp.n_keep == 1);
    u[120] = t[120];
    u[100] = -5;                                                /* shares 100 */
    CHECK(PLAN(u, 300, 260) == OK && sp.start == 100 && sp.n_keep == 1);
    u[100] = t[100];
    u[99] = -5;                                                 /* shares 99 */
    CHECK(PLAN(u, 300, 260) == OK && sp.start == 0 && sp.n_keep == 0);
    CHECK(PLAN(v, 300, 50) == OK && sp.start == 0 && sp.kind == NEW);  /* unrelated */
    CHECK(ds4_kvchunk_chain_len(ch) == 3);

    /* A checkpoint gone from the index: the next save cuts the chain back. */
    ds4_kvchunk_hash h200 = ds4_kvchunk_chain_at(ch, 1).hash;
    CHECK(ds4_kvchunk_remove(kc, &h200) == OK);
    CHECK(!ds4_kvchunk_chain_check(kc, ch, err, sizeof(err)));
    CHECK(do_save(kc, ch, t, 300, 300, true, 10, &sp) == OK);
    CHECK(sp.kind == NEW && sp.start == 100 && sp.n_keep == 1);
    CHECK(ds4_kvchunk_chain_len(ch) == 2 && ds4_kvchunk_chain_at(ch, 1).end == 300);
    CHECK(ds4_kvchunk_chain_check(kc, ch, err, sizeof(err)));
    CHECK(ds4_kvchunk_chain_ids(ch, &n_ids) && n_ids == 300);

    /* SAME after a rewind cuts the chain to the rewound tip. */
    CHECK(do_save(kc, ch, t, 100, 100, true, 10, &sp) == OK && sp.kind == SAME);
    CHECK(ds4_kvchunk_chain_len(ch) == 1);
    CHECK(ds4_kvchunk_chain_ids(ch, &n_ids) && n_ids == 100);
    CHECK(ds4_kvchunk_chain_check(kc, ch, err, sizeof(err)));
    ds4_kvchunk_chain_reset(ch);
    CHECK(ds4_kvchunk_chain_len(ch) == 0);
    CHECK(PLAN(t, 300, 300) == OK && sp.start == 0);
#undef PLAN
    ds4_kvchunk_chain_free(ch);
    free(v);
    free(u);
    free(t);
    ds4_kvchunk_free(kc);
}

static void test_want_head(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(400, 3000);
    const uint64_t HB = 1000, ROW = 10;                         /* T = 100 tokens */
    ds4_kvchunk_save_plan sp;
#define PLAN(p) ds4_kvchunk_plan_save(kc, ch, t, 400, (p), &sp, err, sizeof(err))
#define WANT(trig) ds4_kvchunk_want_head(kc, &sp, DS4_KVCHUNK_TRIGGER_##trig, HB, ROW)

    CHECK(PLAN(50) == OK);
    CHECK(!WANT(PREFILL_CUT) && !WANT(TURN_END));
    CHECK(WANT(SYSTEM_END) && WANT(EVICT) && WANT(SHUTDOWN));
    CHECK(PLAN(100) == OK && WANT(TURN_END));
    CHECK(do_save(kc, ch, t, 400, 100, true, 1, NULL) == OK);
    ds4_kvchunk_hash h100 = tip_of(ch);
    CHECK(head(kc, &h100, HB, 1) == OK);
    CHECK(PLAN(100) == OK && sp.kind == SAME);
    CHECK(!WANT(SYSTEM_END) && !WANT(SHUTDOWN));                /* a readable head is there */
    CHECK(PLAN(150) == OK && !WANT(TURN_END));
    CHECK(do_save(kc, ch, t, 400, 150, true, 1, NULL) == OK);
    CHECK(PLAN(199) == OK && !WANT(PREFILL_CUT));
    CHECK(PLAN(200) == OK && WANT(PREFILL_CUT));
    CHECK(do_save(kc, ch, t, 400, 200, true, 1, NULL) == OK);
    ds4_kvchunk_hash h200 = tip_of(ch);
    CHECK(head(kc, &h200, HB, 1) == OK);
    CHECK(PLAN(250) == OK && !WANT(TURN_END));

    /* The head at the tip removed: the rule measures from the head before. */
    CHECK(ds4_kvchunk_clear_head(kc, &h200) == OK);
    CHECK(PLAN(250) == OK && WANT(TURN_END));
    CHECK(PLAN(200) == OK && sp.kind == SAME && WANT(TURN_END));
    /* A foreign head is not a head for the rule. */
    ds4_kvchunk_head fh = {true, true, 30, 3};
    CHECK(ds4_kvchunk_set_head(kc, &h200, &fh, 0, err, sizeof(err)) == OK);
    CHECK(PLAN(250) == OK && WANT(TURN_END));
    CHECK(PLAN(200) == OK && WANT(SYSTEM_END));
#undef WANT
#undef PLAN
    ds4_kvchunk_chain_free(ch);
    free(t);
    ds4_kvchunk_free(kc);
}

/* ---- unit tests: lookup, adopt, touch ---- */

static const ds4_kvchunk_hash *leaf_of(const ds4_kvchunk_candidate *c) {
    return &c->path[c->n_path - 1];
}

static bool leaves_are(const ds4_kvchunk_candidates *cs, const ds4_kvchunk_chunk *const *want,
                       size_t n) {
    if (cs->n != n) return false;
    for (size_t i = 0; i < n; i++) {
        if (!heq(leaf_of(&cs->c[i]), &want[i]->hash)) return false;
    }
    return true;
}

static void test_lookup(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    ds4_kvchunk_chunk x1 = mk(11, root, 0, 10, 10, 100);
    ds4_kvchunk_chunk x2 = mk(12, x1.hash, 10, 30, 30, 90);
    ds4_kvchunk_chunk x3 = mk(13, x2.hash, 30, 50, 0, 80);
    ds4_kvchunk_chunk x4 = mk(14, x3.hash, 50, 60, 60, 70);
    /* y1 has x1's text key on another token path (rule 5). */
    ds4_kvchunk_chunk y1 = mk(21, root, 0, 12, 10, 200);
    ds4_kvchunk_chunk y2 = mk(22, y1.hash, 12, 40, 30, 150);
    ds4_kvchunk_chunk z1 = mk(31, root, 0, 10, 10, 300);
    ds4_kvchunk_chunk w1 = mk(41, other_root(), 0, 10, 10, 999);  /* another root */
    const ds4_kvchunk_chunk *all[] = {&x1, &x2, &x3, &x4, &y1, &y2, &w1};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) CHECK(add(kc, all[i]) == OK);
    CHECK(head(kc, &x1.hash, 50, 1) == OK);
    CHECK(head(kc, &x4.hash, 50, 1) == OK);
    CHECK(head(kc, &y2.hash, 50, 1) == OK);
    CHECK(head(kc, &w1.hash, 50, 1) == OK);
    ds4_kvchunk_text_key keys[] = {tkey(10, 0), tkey(30, 0), tkey(60, 0)};
    ds4_kvchunk_candidates cs;

    ds4_kvchunk_lookup(kc, keys, 3, &cs);
    const ds4_kvchunk_chunk *o1[] = {&x4, &y2, &x2, &x1, &y1};
    CHECK(leaves_are(&cs, o1, 5));
    if (cs.n == 5) {
        CHECK(cs.c[0].n_path == 4 && cs.c[0].n_load == 4 && cs.c[0].head_end == 60);
        CHECK(cs.c[0].match_end == 60 && cs.c[0].text_len == 60 && cs.c[0].last_use == 70);
        CHECK(heq(&cs.c[0].path[0], &x1.hash) && heq(&cs.c[0].path[2], &x3.hash));
        CHECK(cs.c[1].n_path == 2 && cs.c[1].n_load == 2 && cs.c[1].head_end == 40);
        CHECK(cs.c[2].n_path == 2 && cs.c[2].n_load == 1 && cs.c[2].head_end == 10);
        CHECK(cs.c[2].text_len == 30 && cs.c[2].match_end == 30);
        CHECK(cs.c[3].n_load == 1 && cs.c[3].head_end == 10 && cs.c[3].text_len == 10);
        CHECK(cs.c[4].n_load == 0 && cs.c[4].head_end == 0 && cs.c[4].match_end == 12);
    }
    ds4_kvchunk_candidates_free(&cs);
    CHECK(cs.n == 0 && cs.c == NULL);

    /* Equal head end and length: the most recent first. */
    CHECK(add(kc, &z1) == OK && head(kc, &z1.hash, 50, 1) == OK);
    ds4_kvchunk_lookup(kc, keys, 3, &cs);
    const ds4_kvchunk_chunk *o2[] = {&x4, &y2, &x2, &z1, &x1, &y1};
    CHECK(leaves_are(&cs, o2, 6));
    ds4_kvchunk_candidates_free(&cs);
    /* A key given twice gives its candidates once; a key that matches
     * nothing adds none. */
    ds4_kvchunk_text_key keys2[] = {tkey(10, 0), tkey(60, 0), tkey(10, 0), tkey(30, 0),
                                    tkey(60, 0), tkey(30, 7)};
    ds4_kvchunk_lookup(kc, keys2, 6, &cs);
    CHECK(leaves_are(&cs, o2, 6));
    ds4_kvchunk_candidates_free(&cs);

    /* A broken chain falls back to a shorter one. */
    CHECK(ds4_kvchunk_remove(kc, &x3.hash) == OK);
    ds4_kvchunk_lookup(kc, keys, 3, &cs);
    const ds4_kvchunk_chunk *o3[] = {&y2, &x2, &z1, &x1, &y1};
    CHECK(leaves_are(&cs, o3, 5));
    ds4_kvchunk_candidates_free(&cs);
    /* A foreign-version entry mid-chain is no match and breaks the chain. */
    CHECK(add(kc, &x3) == OK);
    CHECK(ds4_kvchunk_remove(kc, &x2.hash) == OK);
    ds4_kvchunk_chunk fx2 = foreign(0, 10, 90);
    fx2.hash = x2.hash;
    CHECK(add(kc, &fx2) == OK);
    ds4_kvchunk_lookup(kc, keys, 3, &cs);
    const ds4_kvchunk_chunk *o4[] = {&y2, &z1, &x1, &y1};
    CHECK(leaves_are(&cs, o4, 4));
    ds4_kvchunk_candidates_free(&cs);
    ds4_kvchunk_lookup(kc, keys, 0, &cs);
    CHECK(cs.n == 0);
    ds4_kvchunk_candidates_free(&cs);
    CHECK(ok_check(kc));
    ds4_kvchunk_free(kc);
}

static void test_adopt_and_touch(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    ds4_kvchunk_chain *ch2 = ds4_kvchunk_chain_new();
    int *t = seq(150, 500);
    int *bad = seq(150, 500);
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_entry e;
    uint32_t n_ids;
    CHECK(do_save(kc, ch, t, 150, 40, true, 60, NULL) == OK);
    CHECK(do_save(kc, ch, t, 150, 100, true, 60, NULL) == OK);
    ds4_kvchunk_hash h40 = ds4_kvchunk_chain_at(ch, 0).hash;
    ds4_kvchunk_hash h100 = tip_of(ch);
    CHECK(head(kc, &h40, 50, 60) == OK);

    size_t nl;
    uint64_t *lens = ds4_kvchunk_key_lengths(kc, 120, &nl);
    CHECK(nl == 2 && lens[0] == 40 && lens[1] == 100);
    ds4_kvchunk_text_key keys[2];
    for (size_t i = 0; i < 2 && i < nl; i++) {
        keys[i].text_len = lens[i];
        keys[i].digest = text_digest(t, lens[i]);
    }
    free(lens);
    ds4_kvchunk_candidates cs;
    ds4_kvchunk_lookup(kc, keys, 2, &cs);
    CHECK(cs.n == 2);
    if (cs.n != 2) goto out;
    const ds4_kvchunk_candidate *c = &cs.c[0];
    CHECK(heq(leaf_of(c), &h100) && c->n_path == 2 && c->n_load == 1);
    CHECK(c->head_end == 40 && c->match_end == 100 && c->text_len == 100);

    CHECK(ds4_kvchunk_chain_adopt(kc, ch2, c, t, 99, err, sizeof(err)) == DS4_KVCHUNK_ERR_RANGE);
    bad[70]++;
    CHECK(ds4_kvchunk_chain_adopt(kc, ch2, c, bad, 100, err, sizeof(err)) == DS4_KVCHUNK_ERR_HASH_MISMATCH);
    CHECK(ds4_kvchunk_chain_len(ch2) == 0);
    CHECK(ds4_kvchunk_chain_adopt(kc, ch2, c, t, 100, err, sizeof(err)) == OK);
    CHECK(ds4_kvchunk_chain_len(ch2) == 2 && hval(tip_of(ch2), h100));
    const int *ids = ds4_kvchunk_chain_ids(ch2, &n_ids);
    CHECK(n_ids == 100 && memcmp(ids, t, 100 * sizeof(int)) == 0);
    CHECK(ds4_kvchunk_chain_check(kc, ch2, err, sizeof(err)));
    /* A save after the load continues the adopted chain. */
    CHECK(ds4_kvchunk_plan_save(kc, ch2, t, 120, 120, &sp, err, sizeof(err)) == OK);
    CHECK(sp.kind == NEW && sp.start == 100 && sp.n_keep == 2);

    /* Load touches: the path root to leaf, then the head at h. */
    ds4_kvchunk_touch_list tl;
    CHECK(ds4_kvchunk_plan_touch_load(kc, c, 120, &tl) == OK);
    CHECK(tl.clock == 120 && tl.n == 3);
    if (tl.n == 3) {
        CHECK(heq(&tl.item[0].hash, &h40) && !tl.item[0].head);
        CHECK(heq(&tl.item[1].hash, &h100) && !tl.item[1].head);
        CHECK(heq(&tl.item[2].hash, &h40) && tl.item[2].head);
    }
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, 4) == DS4_KVCHUNK_ERR_RANGE);
    /* A crash after the first touch: rule 6 still holds. */
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, 1) == OK);
    CHECK(ds4_kvchunk_get(kc, &h40, &e) && e.chunk.last_use == 120 && e.head.last_use == 60);
    CHECK(ds4_kvchunk_get(kc, &h100, &e) && e.chunk.last_use == 60);
    CHECK(ok_check(kc));
    ds4_kvchunk_touch_list_free(&tl);
    /* Files already at the clock are skipped. */
    CHECK(ds4_kvchunk_plan_touch_load(kc, c, 120, &tl) == OK);
    CHECK(tl.n == 2 && heq(&tl.item[0].hash, &h100) && tl.item[1].head);
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, tl.n) == OK);
    ds4_kvchunk_touch_list_free(&tl);
    /* The clock stepped back: nothing to touch. */
    CHECK(ds4_kvchunk_plan_touch_load(kc, c, 90, &tl) == OK);
    CHECK(tl.n == 0 && tl.clock == 90);
    ds4_kvchunk_touch_list_free(&tl);

    /* Save touches.  NEW: the chain to its parent, no head. */
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 150, 150, &sp, err, sizeof(err)) == OK);
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, 300, &tl) == OK);
    CHECK(tl.n == 2 && !tl.item[0].head && !tl.item[1].head && heq(&tl.item[1].hash, &h100));
    ds4_kvchunk_touch_list_free(&tl);
    /* SAME and EXISTS: the target and its head. */
    CHECK(head(kc, &h100, 50, 60) == OK);
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 150, 100, &sp, err, sizeof(err)) == OK && sp.kind == SAME);
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, 300, &tl) == OK);
    CHECK(tl.n == 3 && heq(&tl.item[1].hash, &h100) && tl.item[2].head);
    CHECK(heq(&tl.item[2].hash, &h100));
    /* An item that is gone by the time of the apply. */
    CHECK(ds4_kvchunk_clear_head(kc, &h100) == OK);
    CHECK(ds4_kvchunk_touch_applied(kc, &tl, tl.n) == DS4_KVCHUNK_ERR_NOT_FOUND);
    ds4_kvchunk_touch_list_free(&tl);
    ds4_kvchunk_chain *ch3 = ds4_kvchunk_chain_new();
    CHECK(ds4_kvchunk_plan_save(kc, ch3, t, 150, 40, &sp, err, sizeof(err)) == OK && sp.kind == EXISTS);
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, 400, &tl) == OK);
    CHECK(tl.n == 2 && heq(&tl.item[0].hash, &h40) && tl.item[1].head);
    ds4_kvchunk_touch_list_free(&tl);
    ds4_kvchunk_chain_free(ch3);
    ds4_kvchunk_save_plan sp_new;
    CHECK(ds4_kvchunk_plan_save(kc, ch2, t, 150, 150, &sp_new, err, sizeof(err)) == OK);
    CHECK(sp_new.kind == NEW && sp_new.start == 100);

    /* The chain broke after the lookup and the plans: no touch, no load,
     * no write. */
    CHECK(ds4_kvchunk_remove(kc, &h40) == OK);
    ds4_kvchunk_chain *ch4 = ds4_kvchunk_chain_new();
    CHECK(ds4_kvchunk_chain_adopt(kc, ch4, c, t, 100, err, sizeof(err)) == DS4_KVCHUNK_ERR_INCOMPLETE);
    CHECK(ds4_kvchunk_plan_touch_load(kc, c, 500, &tl) == DS4_KVCHUNK_ERR_INCOMPLETE);
    CHECK(tl.n == 0);
    ds4_kvchunk_touch_list_free(&tl);
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, 500, &tl) == DS4_KVCHUNK_ERR_INCOMPLETE);
    CHECK(tl.n == 0);
    ds4_kvchunk_touch_list_free(&tl);
    CHECK(ds4_kvchunk_plan_touch_save(kc, &sp_new, 500, &tl) == DS4_KVCHUNK_ERR_INCOMPLETE);
    CHECK(tl.n == 0);
    ds4_kvchunk_touch_list_free(&tl);
    ds4_kvchunk_chain_free(ch4);
out:
    ds4_kvchunk_candidates_free(&cs);
    ds4_kvchunk_chain_free(ch2);
    ds4_kvchunk_chain_free(ch);
    free(bad);
    free(t);
    ds4_kvchunk_free(kc);
}

/* ---- unit tests: reclaim ---- */

static bool victims_are(const ds4_kvchunk_reclaim *r, const ds4_kvchunk_hash *const *h,
                        const bool *chunk, size_t n) {
    if (r->n != n) return false;
    for (size_t i = 0; i < n; i++) {
        if (!heq(&r->v[i].hash, h[i]) || r->v[i].chunk != chunk[i]) return false;
    }
    return true;
}

static void test_reclaim(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    int *P = seq(30, 1000), *Q = seq(25, 2000);
    ds4_kvchunk_chunk p1 = real(P, 0, 10, &root, 50);
    ds4_kvchunk_chunk p2 = real(P, 10, 20, &p1.hash, 50);
    ds4_kvchunk_chunk p3 = real(P, 20, 30, &p2.hash, 40);
    ds4_kvchunk_chunk q1 = real(Q, 0, 15, &root, 60);
    ds4_kvchunk_chunk q2 = real(Q, 15, 25, &q1.hash, 60);
    ds4_kvchunk_chunk f = foreign(77, 100, 45);
    const ds4_kvchunk_chunk *all[] = {&p1, &p2, &p3, &q1, &q2, &f};
    for (size_t i = 0; i < 6; i++) CHECK(add(kc, all[i]) == OK);
    CHECK(ok_check(kc));
    static const bool C[] = {true, true, true, true}, H[] = {false, false, false, false};
    ds4_kvchunk_budget b = {600, 1000, 0, 0};
    ds4_kvchunk_reclaim r;
#define RECLAIM(chains, n_chains, pending) ds4_kvchunk_plan_reclaim(kc, &b, (chains), (n_chains), (pending), &r)

    RECLAIM(NULL, 0, NULL);
    CHECK(r.n == 0 && r.chunks_fit && r.heads_fit && r.stranded == 0);
    ds4_kvchunk_reclaim_free(&r);
    b.chunk_budget = 500;
    RECLAIM(NULL, 0, NULL);
    const ds4_kvchunk_hash *v1[] = {&p3.hash};
    CHECK(victims_are(&r, v1, C, 1));
    ds4_kvchunk_reclaim_free(&r);
    /* Foreign entries are ordinary victims, by their own mtime. */
    b.chunk_budget = 400;
    RECLAIM(NULL, 0, NULL);
    const ds4_kvchunk_hash *v2[] = {&p3.hash, &f.hash};
    CHECK(victims_are(&r, v2, C, 2));
    ds4_kvchunk_reclaim_free(&r);
    /* A tie in mtime: the largest end first, so a child before its parent. */
    b.chunk_budget = 300;
    RECLAIM(NULL, 0, NULL);
    const ds4_kvchunk_hash *v3[] = {&p3.hash, &f.hash, &p2.hash};
    CHECK(victims_are(&r, v3, C, 3) && r.stranded == 0);
    ds4_kvchunk_reclaim_free(&r);
    b.chunk_budget = 600;
    b.incoming_chunk = 100;
    RECLAIM(NULL, 0, NULL);
    CHECK(victims_are(&r, v1, C, 1));
    ds4_kvchunk_reclaim_free(&r);
    b.incoming_chunk = 0;

    /* A live chain is never a victim. */
    ds4_kvchunk_chain *chq = ds4_kvchunk_chain_new();
    static const uint32_t qcuts[] = {15, 25};
    follow(kc, chq, Q, 25, qcuts, 2);
    const ds4_kvchunk_chain *chains[] = {chq};
    b.chunk_budget = 200;
    RECLAIM(chains, 1, NULL);
    const ds4_kvchunk_hash *v4[] = {&p3.hash, &f.hash, &p2.hash, &p1.hash};
    CHECK(victims_are(&r, v4, C, 4) && r.chunks_fit);
    ds4_kvchunk_reclaim_free(&r);
    b.chunk_budget = 100;
    RECLAIM(chains, 1, NULL);
    CHECK(r.n == 0 && !r.chunks_fit);
    ds4_kvchunk_reclaim_free(&r);

    /* The pending save's chain is protected. */
    ds4_kvchunk_chain *chp = ds4_kvchunk_chain_new();
    static const uint32_t pcuts[] = {10, 20};
    follow(kc, chp, P, 30, pcuts, 2);
    ds4_kvchunk_save_plan pend;
    CHECK(ds4_kvchunk_plan_save(kc, chp, P, 30, 30, &pend, err, sizeof(err)) == OK);
    CHECK(pend.kind == EXISTS && heq(&pend.hash, &p3.hash));
    b.chunk_budget = 300;
    RECLAIM(NULL, 0, &pend);
    const ds4_kvchunk_hash *v5[] = {&f.hash, &q2.hash, &q1.hash};
    CHECK(victims_are(&r, v5, C, 3));
    ds4_kvchunk_reclaim_free(&r);

    /* Heads: their own budget and LRU; a chunk takes its head. */
    CHECK(head(kc, &p3.hash, 50, 10) == OK);
    CHECK(head(kc, &q1.hash, 50, 20) == OK);
    CHECK(head(kc, &p1.hash, 50, 30) == OK);
    b.chunk_budget = 600;
    b.head_budget = 150;
    RECLAIM(NULL, 0, NULL);
    CHECK(r.n == 0 && r.heads_fit);
    ds4_kvchunk_reclaim_free(&r);
    b.head_budget = 100;
    RECLAIM(NULL, 0, NULL);
    CHECK(victims_are(&r, v1, H, 1));
    ds4_kvchunk_reclaim_free(&r);
    b.head_budget = 50;
    RECLAIM(NULL, 0, NULL);
    const ds4_kvchunk_hash *v6[] = {&p3.hash, &q1.hash};
    CHECK(victims_are(&r, v6, H, 2));
    ds4_kvchunk_reclaim_free(&r);
    b.chunk_budget = 500;
    b.head_budget = 100;
    RECLAIM(NULL, 0, NULL);
    CHECK(victims_are(&r, v1, C, 1) && r.heads_fit);           /* its head went too */
    ds4_kvchunk_reclaim_free(&r);
    b.chunk_budget = 600;
    b.head_budget = 50;
    RECLAIM(NULL, 0, &pend);
    const ds4_kvchunk_hash *v7[] = {&q1.hash, &p1.hash};
    CHECK(victims_are(&r, v7, H, 2));                           /* p3's head is pending */
    ds4_kvchunk_reclaim_free(&r);
    b.head_budget = 40;
    RECLAIM(NULL, 0, &pend);
    CHECK(r.n == 0 && !r.heads_fit && r.chunks_fit);
    ds4_kvchunk_reclaim_free(&r);
    b.head_budget = 150;
    b.incoming_head = 50;
    RECLAIM(NULL, 0, NULL);
    CHECK(victims_are(&r, v1, H, 1));
    ds4_kvchunk_reclaim_free(&r);
    b.incoming_head = 0;
    /* A foreign head counts and goes by its own mtime. */
    ds4_kvchunk_head fh = {true, true, 20, 5};
    CHECK(ds4_kvchunk_set_head(kc, &q2.hash, &fh, 0, err, sizeof(err)) == OK);
    RECLAIM(NULL, 0, NULL);
    const ds4_kvchunk_hash *v8[] = {&q2.hash};
    CHECK(victims_are(&r, v8, H, 1));
    ds4_kvchunk_reclaim_free(&r);
#undef RECLAIM

    /* A rule-6 violation: check() and reclaim both report it. */
    ds4_kvchunk *k2 = mkkc();
    ds4_kvchunk_chunk s1 = real(P, 0, 10, &root, 50);
    ds4_kvchunk_chunk s2 = real(P, 10, 20, &s1.hash, 70);
    CHECK(add(k2, &s1) == OK && add(k2, &s2) == OK);
    CHECK(!ds4_kvchunk_check(k2, err, sizeof(err)) && strstr(err, "rule 6") != NULL);
    ds4_kvchunk_budget b2 = {100, 100, 0, 0};
    ds4_kvchunk_plan_reclaim(k2, &b2, NULL, 0, NULL, &r);
    const ds4_kvchunk_hash *v9[] = {&s1.hash};
    CHECK(victims_are(&r, v9, C, 1) && r.stranded == 1);
    ds4_kvchunk_reclaim_free(&r);
    ds4_kvchunk_free(k2);

    ds4_kvchunk_chain_free(chp);
    ds4_kvchunk_chain_free(chq);
    free(Q);
    free(P);
    ds4_kvchunk_free(kc);
}

static void test_status_names(void) {
    for (int a = DS4_KVCHUNK_OK; a <= DS4_KVCHUNK_ERR_CLOCK; a++) {
        const char *na = ds4_kvchunk_status_name((ds4_kvchunk_status)a);
        CHECK(strcmp(na, "unknown") != 0);
        for (int b = a + 1; b <= DS4_KVCHUNK_ERR_CLOCK; b++) {
            CHECK(strcmp(na, ds4_kvchunk_status_name((ds4_kvchunk_status)b)) != 0);
        }
    }
}

/* The exported token hash is the design's: LE32 ids after prev, and the
 * same value a plan names its checkpoint with. */
static void test_token_hash(void) {
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(50, 0x10203);
    ds4_kvchunk_hash r = root_h(), h;
    ds4_kvchunk_token_hash(kc, &r, t, 50, &h);
    CHECK(hval(h, ids_hash(&r, t, 50)));
    ds4_kvchunk_hash empty = ids_hash(&r, t, 0);
    ds4_kvchunk_token_hash(kc, &r, t, 0, &h);
    CHECK(heq(&h, &empty));
    ds4_kvchunk_save_plan sp;
    CHECK(ds4_kvchunk_plan_save(kc, ch, t, 50, 50, &sp, err, sizeof(err)) == OK);
    ds4_kvchunk_token_hash(kc, &r, t, 50, &h);
    CHECK(heq(&h, &sp.hash));
    free(t);
    ds4_kvchunk_chain_free(ch);
    ds4_kvchunk_free(kc);
}

/* ---- the in-memory KV directory for tests 8 and 9 ---- */

enum { W_SESS = 4, W_TMPL = 3, W_TMPL_LEN = 48, W_MAX_TOK = 320, W_CAP = 400 };
#define W_ROW 16u
#define W_HDR 128u
#define W_HEAD 400u
#define W_CHUNK_BUDGET 60000u
#define W_HEAD_BUDGET 2400u

typedef struct {
    ds4_kvchunk_hash hash;
    bool is_head;
    bool foreign;
    bool has_facts;             /* false: a foreign file of unknown origin */
    bool short_file;            /* a power loss cut it */
    uint64_t size;              /* fstat */
    uint64_t declared;          /* what the header says */
    uint64_t mtime;
    ds4_kvchunk_chunk facts;    /* chunk: the header as written */
    int *ids;                   /* chunk: the ids of [start, end) */
} dfile;

typedef struct {
    int tok[W_CAP];
    uint32_t n;
    int hist[W_CAP];            /* the tokens lost in the last crash */
    uint32_t n_hist;
    uint32_t hist_cuts[W_CAP];  /* its chain's cuts before the crash */
    size_t n_hist_cuts;
    ds4_kvchunk_chain *ch;
} wsess;

typedef struct {
    size_t kind[3], failed, crashes, shorts, orphans, foreign, replaced, victims;
    size_t loads, fallbacks, misses, raised, refused;
    size_t other_root;
} wcount;

typedef struct {
    uint64_t rng, seed;
    long step;
    const char *op;
    bool faults;                /* failed writes, crashes, reclaim */
    ds4_kvchunk_hash root;
    ds4_kvchunk *kc;
    dfile *f;
    size_t nf, capf;
    wsess s[W_SESS];
    int tmpl[W_TMPL][W_TMPL_LEN];
    uint64_t clock;
    wcount n;
} world;

static bool wfail(world *w, int line, const char *cond) {
    fprintf(stderr, "FAIL %s:%d: %s (seed %llu step %ld op %s; last error: %s)\n",
            __FILE__, line, cond, (unsigned long long)w->seed, w->step,
            w->op ? w->op : "-", err);
    failures++;
    return false;
}

#define WREQ(w, cond) do { if (!(cond)) return wfail((w), __LINE__, #cond); } while (0)

static uint64_t rnd(world *w) {
    uint64_t z = (w->rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static uint32_t rndn(world *w, uint32_t n) { return n ? (uint32_t)(rnd(w) % n) : 0; }
static bool chance(world *w, uint32_t num, uint32_t den) { return rndn(w, den) < num; }

static long dfind(const world *w, const ds4_kvchunk_hash *h, bool is_head) {
    for (size_t i = 0; i < w->nf; i++) {
        if (w->f[i].is_head == is_head && heq(&w->f[i].hash, h)) return (long)i;
    }
    return -1;
}

/* A readable chunk file. */
static const dfile *dchunk(const world *w, const ds4_kvchunk_hash *h) {
    long i = dfind(w, h, false);
    return i >= 0 && !w->f[i].foreign ? &w->f[i] : NULL;
}

static bool dhead(const world *w, const ds4_kvchunk_hash *h) {
    long i = dfind(w, h, true);
    return i >= 0 && !w->f[i].foreign;
}

static void ddel(world *w, size_t i) {
    free(w->f[i].ids);
    w->f[i] = w->f[--w->nf];
}

static bool ddelete(world *w, const ds4_kvchunk_hash *h, bool is_head) {
    long i = dfind(w, h, is_head);
    if (i < 0) return false;
    ddel(w, (size_t)i);
    return true;
}

/* The rename: a file of the same name is replaced. */
static void dput(world *w, const dfile *nf) {
    long i = dfind(w, &nf->hash, nf->is_head);
    if (i >= 0) {
        free(w->f[i].ids);
        w->f[i] = *nf;
        return;
    }
    if (w->nf == w->capf) {
        w->capf = w->capf ? w->capf * 2 : 64;
        w->f = realloc(w->f, w->capf * sizeof(*w->f));
    }
    w->f[w->nf++] = *nf;
}

/* The disk's own answer: is the chain of h complete? */
static bool dcomplete(const world *w, const ds4_kvchunk_hash *h) {
    ds4_kvchunk_hash x = *h;
    for (size_t steps = 0; steps <= w->nf; steps++) {
        const dfile *f = dchunk(w, &x);
        if (!f) return false;
        if (f->facts.start == 0) return heq(&f->facts.parent, &w->root);
        const dfile *p = dchunk(w, &f->facts.parent);
        if (!p || p->facts.end != f->facts.start) return false;
        x = f->facts.parent;
    }
    return false;
}

static uint32_t dlast_head_end(const world *w, const ds4_kvchunk_hash *h) {
    ds4_kvchunk_hash x = *h;
    for (size_t steps = 0; steps <= w->nf; steps++) {
        const dfile *f = dchunk(w, &x);
        if (!f) return 0;
        if (dhead(w, &x)) return f->facts.end;
        if (f->facts.start == 0) return 0;
        x = f->facts.parent;
    }
    return 0;
}

static void w_init(world *w, uint64_t seed, bool faults) {
    memset(w, 0, sizeof(*w));
    w->seed = seed;
    w->rng = seed * 0x2545f4914f6cdd1dull + 1;
    w->faults = faults;
    w->root = root_h();
    w->kc = ds4_kvchunk_new(&w->root, test_hash, NULL);
    w->clock = 6000000;
    for (int k = 0; k < W_TMPL; k++) {
        for (int i = 0; i < W_TMPL_LEN; i++) w->tmpl[k][i] = 100 + (int)rndn(w, 1000);
    }
    for (int i = 0; i < W_SESS; i++) w->s[i].ch = ds4_kvchunk_chain_new();
}

static void w_free(world *w) {
    for (size_t i = 0; i < w->nf; i++) free(w->f[i].ids);
    free(w->f);
    for (int i = 0; i < W_SESS; i++) ds4_kvchunk_chain_free(w->s[i].ch);
    ds4_kvchunk_free(w->kc);
}

/* Session tokens: a template prefix (a system prompt), then tokens from a
 * small alphabet, so that sessions share prefixes and cuts. */
static void w_extend(world *w, wsess *s, uint32_t k) {
    if (s->n == 0) {
        uint32_t len = 4 + rndn(w, W_TMPL_LEN - 3);
        memcpy(s->tok, w->tmpl[rndn(w, W_TMPL)], len * sizeof(int));
        s->n = len;
    }
    while (k-- && s->n < W_MAX_TOK) s->tok[s->n++] = (int)rndn(w, 4);
}

/* The derive of rule 4, computed here from the chain's ids and the disk. */
static void w_derive(const world *w, const wsess *s, uint32_t *tip, size_t *keep,
                     ds4_kvchunk_hash *parent) {
    uint32_t n_ids;
    const int *ids = ds4_kvchunk_chain_ids(s->ch, &n_ids);
    uint32_t lim = n_ids < s->n ? n_ids : s->n, common = 0;
    while (common < lim && ids[common] == s->tok[common]) common++;
    size_t k = 0, len = ds4_kvchunk_chain_len(s->ch);
    while (k < len) {
        ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, k);
        if (cp.end > common || !dchunk(w, &cp.hash)) break;
        k++;
    }
    *keep = k;
    *tip = k ? ds4_kvchunk_chain_at(s->ch, k - 1).end : 0;
    *parent = k ? ds4_kvchunk_chain_at(s->ch, k - 1).hash : w->root;
}

static bool w_crash(world *w);

/* The touch list is root to leaf, the head last, only files older than its
 * clock. */
static bool w_touch_check(world *w, const ds4_kvchunk_touch_list *tl) {
    uint32_t prev_end = 0;
    for (size_t i = 0; i < tl->n; i++) {
        long j = dfind(w, &tl->item[i].hash, tl->item[i].head);
        WREQ(w, j >= 0 && !w->f[j].foreign);
        WREQ(w, w->f[j].mtime < tl->clock);
        if (tl->item[i].head) {
            WREQ(w, i == tl->n - 1);
            continue;
        }
        WREQ(w, w->f[j].facts.start >= prev_end);
        prev_end = w->f[j].facts.end;
    }
    return true;
}

static void w_touch_disk(world *w, const ds4_kvchunk_touch_list *tl, size_t n) {
    for (size_t i = 0; i < n; i++) {
        long j = dfind(w, &tl->item[i].hash, tl->item[i].head);
        if (j >= 0) w->f[j].mtime = tl->clock;
    }
}

/* Every chunk on the chain of h (and h's head when head) is at clock or
 * later. */
static bool w_path_touched(world *w, const ds4_kvchunk_hash *h, uint64_t clock) {
    ds4_kvchunk_hash x = *h;
    for (size_t steps = 0; steps <= w->nf; steps++) {
        const dfile *f = dchunk(w, &x);
        WREQ(w, f && f->mtime >= clock);
        if (f->facts.start == 0) return true;
        x = f->facts.parent;
    }
    return wfail(w, __LINE__, "parent walk too long");
}

static bool w_protected(const world *w, const ds4_kvchunk_hash *h,
                        const ds4_kvchunk_save_plan *pending) {
    for (int i = 0; i < W_SESS; i++) {
        size_t len = ds4_kvchunk_chain_len(w->s[i].ch);
        for (size_t k = 0; k < len; k++) {
            ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(w->s[i].ch, k);
            if (heq(&cp.hash, h)) return true;
        }
    }
    if (!pending) return false;
    if (heq(&pending->hash, h)) return true;
    if (!pending->start) return false;
    ds4_kvchunk_hash x = pending->parent;
    for (size_t steps = 0; steps <= w->nf; steps++) {
        if (heq(&x, h)) return true;
        const dfile *f = dchunk(w, &x);
        if (!f || f->facts.start == 0) return false;
        x = f->facts.parent;
    }
    return false;
}

/* True when (t, end) comes before (t2, end2) in the reclaim order. */
static bool before(uint64_t t, uint32_t end, uint64_t t2, uint32_t end2) {
    return t < t2 || (t == t2 && end > end2);
}

static bool w_reclaim(world *w, uint64_t cb, uint64_t hb, uint64_t inc_c, uint64_t inc_h,
                      const ds4_kvchunk_save_plan *pending, bool *chunks_fit,
                      bool *heads_fit) {
    const ds4_kvchunk_chain *chains[W_SESS];
    for (int i = 0; i < W_SESS; i++) chains[i] = w->s[i].ch;
    ds4_kvchunk_budget b = {cb, hb, inc_c, inc_h};
    ds4_kvchunk_reclaim r;
    ds4_kvchunk_plan_reclaim(w->kc, &b, chains, W_SESS, pending, &r);
    WREQ(w, r.stranded == 0);
    bool any_c = false, any_h = false;
    uint64_t ct = 0, ht = 0;
    uint64_t cbytes = 0, hbytes = 0;    /* the last victim's size */
    bool heads_started = false;
    uint32_t ce = 0, he = 0;
    for (size_t i = 0; i < r.n; i++) {
        ds4_kvchunk_entry e;
        WREQ(w, ds4_kvchunk_get(w->kc, &r.v[i].hash, &e));
        if (r.v[i].chunk) {
            WREQ(w, r.chunks_fit && !w_protected(w, &r.v[i].hash, pending));  /* I10 */
            /* In the order taken: chunks first, oldest first. */
            WREQ(w, !heads_started);
            WREQ(w, !any_c || !before(e.chunk.last_use, e.chunk.end, ct, ce));
            ct = e.chunk.last_use;
            ce = e.chunk.end;
            cbytes = e.chunk.bytes;
            any_c = true;
        } else {
            WREQ(w, r.heads_fit && e.head.present);
            WREQ(w, !pending || !heq(&r.v[i].hash, &pending->hash));
            WREQ(w, !any_h || !before(e.head.last_use, e.chunk.end, ht, he));
            heads_started = true;
            ht = e.head.last_use;
            he = e.chunk.end;
            hbytes = e.head.bytes;
            any_h = true;
        }
    }
    for (size_t i = 0; i < r.n; i++) {
        if (r.v[i].chunk) {
            ddelete(w, &r.v[i].hash, true);
            WREQ(w, ddelete(w, &r.v[i].hash, false));
            WREQ(w, ds4_kvchunk_remove(w->kc, &r.v[i].hash) == OK);
        } else {
            WREQ(w, ddelete(w, &r.v[i].hash, true));
            WREQ(w, ds4_kvchunk_clear_head(w->kc, &r.v[i].hash) == OK);
        }
    }
    /* No parent deleted while its child survives. */
    for (size_t i = 0; i < r.n; i++) {
        if (!r.v[i].chunk) continue;
        for (size_t j = 0; j < w->nf; j++) {
            const dfile *f = &w->f[j];
            if (f->is_head || f->foreign || f->facts.start == 0) continue;
            WREQ(w, !heq(&f->facts.parent, &r.v[i].hash));
        }
    }
    /* Nothing that comes before the last victim survived. */
    uint64_t kept = 0, hkept = 0;
    for (size_t j = 0; j < w->nf; j++) {
        const dfile *f = &w->f[j];
        ds4_kvchunk_entry e;
        WREQ(w, ds4_kvchunk_get(w->kc, &f->hash, &e));
        if (f->is_head) {
            if (pending && heq(&f->hash, &pending->hash)) {
                hkept += e.head.bytes;
                continue;
            }
            WREQ(w, !any_h || !before(e.head.last_use, e.chunk.end, ht, he));
            continue;
        }
        if (w_protected(w, &f->hash, pending)) {
            kept += e.chunk.bytes;
            continue;
        }
        WREQ(w, !any_c || !before(e.chunk.last_use, e.chunk.end, ct, ce));
    }
    ds4_kvchunk_stats st;
    ds4_kvchunk_stats_get(w->kc, &st);
    /* Enough room, and no more victims than needed: without the last one
     * it would not fit. */
    if (r.chunks_fit) WREQ(w, st.chunk_bytes + inc_c <= cb);
    else WREQ(w, kept + inc_c > cb);
    if (any_c) WREQ(w, st.chunk_bytes + cbytes + inc_c > cb);
    if (r.heads_fit) WREQ(w, st.head_bytes + inc_h <= hb);
    else WREQ(w, hkept + inc_h > hb);
    if (any_h) WREQ(w, st.head_bytes + hbytes + inc_h > hb);
    w->n.victims += r.n;
    *chunks_fit = r.chunks_fit;
    *heads_fit = r.heads_fit;
    ds4_kvchunk_reclaim_free(&r);
    return true;
}

static bool w_put_head(world *w, const ds4_kvchunk_hash *h, uint64_t clock) {
    long old = dfind(w, h, true);
    WREQ(w, old < 0 || w->f[old].foreign);                     /* rule 1 */
    dfile hf;
    memset(&hf, 0, sizeof(hf));
    hf.hash = *h;
    hf.is_head = true;
    hf.size = hf.declared = W_HEAD;
    hf.mtime = clock;
    dput(w, &hf);
    return true;
}

static bool w_set_head(world *w, const ds4_kvchunk_hash *h, uint64_t clock) {
    ds4_kvchunk_head hd = {true, false, W_HEAD, clock};
    WREQ(w, ds4_kvchunk_set_head(w->kc, h, &hd, W_HEAD, err, sizeof(err)) == OK);
    return true;
}

enum { M_OK, M_FAIL, M_CRASH_TOUCH, M_CRASH_COMMIT };

/* One save of s at p, as the server would do it: plan, head decision,
 * reclaim, touches, write, commit. */
static bool w_save(world *w, wsess *s, uint32_t p, ds4_kvchunk_trigger trig) {
    uint32_t tip;
    size_t keep;
    ds4_kvchunk_hash base;
    w_derive(w, s, &tip, &keep, &base);
    ds4_kvchunk_save_plan sp;
    ds4_kvchunk_status st = ds4_kvchunk_plan_save(w->kc, s->ch, s->tok, s->n, p, &sp, err, sizeof(err));
    if (p == 0 || p > s->n || p < tip) {
        WREQ(w, st == DS4_KVCHUNK_ERR_POSITION);
        return true;
    }
    WREQ(w, st == OK);
    WREQ(w, sp.start == tip && sp.end == p && sp.n_keep == keep && heq(&sp.parent, &base));
    if (p == tip) {
        WREQ(w, sp.kind == SAME && heq(&sp.hash, &base));
    } else {
        ds4_kvchunk_hash h = ids_hash(&base, s->tok + tip, p - tip);
        WREQ(w, heq(&sp.hash, &h));
        WREQ(w, sp.kind == (dchunk(w, &h) ? EXISTS : NEW));
    }
    w->n.kind[sp.kind]++;

    bool want = ds4_kvchunk_want_head(w->kc, &sp, trig, W_HEAD, W_ROW);
    bool model;
    if (dhead(w, &sp.hash)) {
        model = false;
    } else if (trig == DS4_KVCHUNK_TRIGGER_SYSTEM_END || trig == DS4_KVCHUNK_TRIGGER_EVICT ||
               trig == DS4_KVCHUNK_TRIGGER_SHUTDOWN) {
        model = true;
    } else {
        uint32_t last = sp.kind != NEW ? dlast_head_end(w, &sp.hash)
                      : sp.start ? dlast_head_end(w, &sp.parent) : 0;
        model = (uint64_t)(sp.end - last) * W_ROW >= W_HEAD;
    }
    WREQ(w, want == model);

    int mode = M_OK;
    if (w->faults) {
        uint32_t r = rndn(w, 40);
        mode = r < 2 ? M_FAIL : r == 2 ? M_CRASH_TOUCH : r == 3 ? M_CRASH_COMMIT : M_OK;
    }
    uint64_t inc_c = sp.kind == NEW ? W_HDR + (uint64_t)W_ROW * (sp.end - sp.start) : 0;
    bool chunks_fit = true, heads_fit = true;
    if (w->faults && !w_reclaim(w, W_CHUNK_BUDGET, W_HEAD_BUDGET, inc_c, want ? W_HEAD : 0,
                                &sp, &chunks_fit, &heads_fit)) {
        return false;
    }

    ds4_kvchunk_touch_list tl;
    WREQ(w, ds4_kvchunk_plan_touch_save(w->kc, &sp, w->clock, &tl) == OK);
    uint64_t clock = w->clock;
    if (sp.kind == NEW) {
        for (size_t j = 0; j < w->nf; j++) {
            const dfile *f = &w->f[j];
            if (f->is_head || f->foreign || f->facts.start == 0) continue;
            if (heq(&f->facts.parent, &sp.hash) && f->mtime > clock) clock = f->mtime;
        }
    }
    WREQ(w, tl.clock == clock);
    if (clock != w->clock) w->n.raised++;
    if (!w_touch_check(w, &tl)) return false;
    if (mode == M_CRASH_TOUCH && tl.n > 0) {
        w_touch_disk(w, &tl, rndn(w, (uint32_t)tl.n));
        ds4_kvchunk_touch_list_free(&tl);
        return w_crash(w);
    }
    w_touch_disk(w, &tl, tl.n);
    WREQ(w, ds4_kvchunk_touch_applied(w->kc, &tl, tl.n) == OK);
    ds4_kvchunk_touch_list_free(&tl);
    if (sp.kind != NEW && !w_path_touched(w, &sp.hash, clock)) return false;
    if (sp.kind == NEW && sp.start && !w_path_touched(w, &sp.parent, clock)) return false;

    bool write_head = want && heads_fit;
    if (sp.kind == NEW) {
        if (mode == M_FAIL || !chunks_fit) {
            w->n.failed++;
            return true;
        }
        dfile nf;
        memset(&nf, 0, sizeof(nf));
        nf.hash = sp.hash;
        nf.has_facts = true;
        nf.size = nf.declared = inc_c;
        nf.mtime = clock;
        ds4_kvchunk_chunk *c = &nf.facts;
        c->hash = sp.hash;
        c->parent = sp.parent;
        c->start = sp.start;
        c->end = sp.end;
        c->start_cursor = cur(sp.start);
        c->end_cursor = cur(sp.end);
        bool known = trig != DS4_KVCHUNK_TRIGGER_EVICT && trig != DS4_KVCHUNK_TRIGGER_SHUTDOWN;
        c->has_text_key = known ? chance(w, 3, 4) : chance(w, 1, 2);
        if (c->has_text_key) {
            c->text_len = sp.end;
            c->text_hash = text_digest(s->tok, sp.end);
        }
        c->bytes = inc_c;
        nf.ids = malloc((sp.end - sp.start) * sizeof(int));
        memcpy(nf.ids, s->tok + sp.start, (sp.end - sp.start) * sizeof(int));
        long old = dfind(w, &sp.hash, false);
        WREQ(w, old < 0 || w->f[old].foreign);                  /* rule 1 */
        if (old >= 0) w->n.replaced++;
        dput(w, &nf);
        if (write_head && !w_put_head(w, &sp.hash, clock)) return false;
        if (mode == M_CRASH_COMMIT) return w_crash(w);
        ds4_kvchunk_chunk_facts facts;
        memset(&facts, 0, sizeof(facts));
        facts.start_cursor = c->start_cursor;
        facts.end_cursor = c->end_cursor;
        facts.has_text_key = c->has_text_key;
        facts.text_len = c->text_len;
        facts.text_hash = c->text_hash;
        facts.bytes = c->bytes;
        WREQ(w, ds4_kvchunk_commit_save(w->kc, s->ch, s->tok, s->n, &sp, &facts, clock,
                                        err, sizeof(err)) == OK);
        if (write_head && !w_set_head(w, &sp.hash, clock)) return false;
    } else {
        WREQ(w, ds4_kvchunk_commit_save(w->kc, s->ch, s->tok, s->n, &sp, NULL, clock,
                                        err, sizeof(err)) == OK);
        if (write_head && (!w_put_head(w, &sp.hash, clock) || !w_set_head(w, &sp.hash, clock))) {
            return false;
        }
    }
    size_t len = ds4_kvchunk_chain_len(s->ch);
    WREQ(w, len == sp.n_keep + (sp.kind == SAME ? 0 : 1));
    WREQ(w, len > 0 && hval(ds4_kvchunk_chain_at(s->ch, len - 1).hash, sp.hash));
    return true;
}

static void shuffle(world *w, size_t *v, size_t n) {
    for (size_t i = n; i > 1; i--) {
        size_t j = rndn(w, (uint32_t)i);
        size_t t = v[i - 1];
        v[i - 1] = v[j];
        v[j] = t;
    }
}

/* The start-up scan: every chunk file, then every head file, in random
 * order.  Short files and orphan heads are deleted. */
static bool w_rebuild(world *w) {
    ds4_kvchunk_free(w->kc);
    w->kc = ds4_kvchunk_new(&w->root, test_hash, NULL);
    size_t *ord = malloc((w->nf + 1) * sizeof(*ord));
    ds4_kvchunk_hash *drop = malloc((w->nf + 1) * sizeof(*drop));
    bool *drop_head = malloc((w->nf + 1) * sizeof(*drop_head));
    size_t n_drop = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t n = 0;
        for (size_t i = 0; i < w->nf; i++) {
            if (w->f[i].is_head == (pass == 1)) ord[n++] = i;
        }
        shuffle(w, ord, n);
        for (size_t k = 0; k < n; k++) {
            const dfile *f = &w->f[ord[k]];
            ds4_kvchunk_status st;
            if (!f->is_head) {
                ds4_kvchunk_chunk c;
                if (f->foreign) {
                    c = foreign(0, f->size, f->mtime);
                    c.hash = f->hash;
                } else {
                    c = f->facts;
                    c.bytes = f->size;
                    c.last_use = f->mtime;
                }
                st = ds4_kvchunk_add(w->kc, &c, f->foreign ? 0 : f->declared, err, sizeof(err));
            } else {
                ds4_kvchunk_head hd = {true, f->foreign, f->size, f->mtime};
                st = ds4_kvchunk_set_head(w->kc, &f->hash, &hd, f->declared, err, sizeof(err));
                if (st == DS4_KVCHUNK_ERR_NOT_FOUND) w->n.orphans++;
            }
            if (st == DS4_KVCHUNK_ERR_SHORT_FILE) {
                WREQ(w, f->short_file);
                w->n.shorts++;
            } else if (st != OK) {
                WREQ(w, f->is_head && st == DS4_KVCHUNK_ERR_NOT_FOUND);
            }
            if (st != OK) {
                drop[n_drop] = f->hash;
                drop_head[n_drop++] = f->is_head;
            }
        }
        for (size_t k = 0; k < n_drop; k++) ddelete(w, &drop[k], drop_head[k]);
        n_drop = 0;
    }
    free(drop_head);
    free(drop);
    free(ord);
    return true;
}

/* The process dies: the slots lose their state.  A power loss can cut
 * files short; an upgrade makes files foreign and leaves unknown ones. */
static bool w_crash(world *w) {
    w->op = "crash";
    w->n.crashes++;
    for (int i = 0; i < W_SESS; i++) {
        wsess *s = &w->s[i];
        memcpy(s->hist, s->tok, s->n * sizeof(int));
        s->n_hist = s->n;
        s->n_hist_cuts = ds4_kvchunk_chain_len(s->ch);
        for (size_t k = 0; k < s->n_hist_cuts; k++) s->hist_cuts[k] = ds4_kvchunk_chain_at(s->ch, k).end;
        s->n = 0;
        ds4_kvchunk_chain_reset(s->ch);
    }
    /* A reboot can set the clock back until NTP corrects it. */
    if (chance(w, 1, 3)) w->clock -= 60ull * (1 + rndn(w, 30));
    uint32_t kind = rndn(w, 4);
    for (size_t i = 0; i < w->nf; i++) {
        dfile *f = &w->f[i];
        if ((kind & 1) && chance(w, 1, 12)) {
            f->size = f->declared - 1 - rndn(w, (uint32_t)(f->declared / 2));
            f->short_file = true;
        }
        if ((kind & 2) && chance(w, 1, 10)) {
            f->foreign = true;
            w->n.foreign++;
        }
    }
    if (kind & 2) {
        for (uint32_t k = rndn(w, 3); k > 0; k--) {
            dfile nf;
            memset(&nf, 0, sizeof(nf));
            nf.hash = hnum(rnd(w));
            nf.is_head = chance(w, 1, 3);
            nf.foreign = true;
            nf.size = nf.declared = 50 + rndn(w, 500);
            nf.mtime = w->clock - 60ull * rndn(w, 1000);
            dput(w, &nf);
            w->n.foreign++;
        }
        /* Files of another model or steering setting: the same text keys
         * under another root.  They are never candidates (I4). */
        ds4_kvchunk_hash other = other_root();
        for (size_t i = 0, n0 = w->nf; i < n0; i++) {
            const dfile *f = &w->f[i];
            if (f->is_head || f->foreign || f->facts.start != 0 || !f->facts.has_text_key ||
                !chance(w, 1, 4)) {
                continue;
            }
            dfile o = *f;
            o.facts.parent = other;
            o.hash = o.facts.hash = ids_hash(&other, f->ids, f->facts.end);
            o.ids = malloc(f->facts.end * sizeof(int));
            memcpy(o.ids, f->ids, f->facts.end * sizeof(int));
            dput(w, &o);
            w->n.other_root++;
        }
    }
    return w_rebuild(w);
}

static bool cand_before(const ds4_kvchunk_candidate *a, const ds4_kvchunk_candidate *b) {
    if (a->head_end != b->head_end) return a->head_end > b->head_end;
    if (a->text_len != b->text_len) return a->text_len > b->text_len;
    if (a->last_use != b->last_use) return a->last_use > b->last_use;
    return memcmp(leaf_of(a)->b, leaf_of(b)->b, DS4_KVCHUNK_HASH_BYTES) < 0;
}

/* Candidates against the disk: each is a complete chain whose leaf has a
 * matching key, the order is strict, and no complete match is missing. */
static bool w_check_candidates(world *w, uint32_t nr, const ds4_kvchunk_text_key *keys,
                               size_t nk, const ds4_kvchunk_candidates *cs) {
    for (size_t i = 0; i < cs->n; i++) {
        const ds4_kvchunk_candidate *c = &cs->c[i];
        WREQ(w, c->n_path > 0);
        ds4_kvchunk_hash prev = w->root;
        uint32_t prev_end = 0, head_end = 0;
        size_t n_load = 0;
        const dfile *f = NULL;
        for (size_t j = 0; j < c->n_path; j++) {
            f = dchunk(w, &c->path[j]);
            WREQ(w, f && heq(&f->facts.parent, &prev) && f->facts.start == prev_end);
            if (dhead(w, &c->path[j])) {
                n_load = j + 1;
                head_end = f->facts.end;
            }
            prev = c->path[j];
            prev_end = f->facts.end;
        }
        WREQ(w, c->n_load == n_load && c->head_end == head_end);
        WREQ(w, c->match_end == f->facts.end && c->last_use == f->mtime);
        WREQ(w, f->facts.has_text_key && c->text_len == f->facts.text_len);
        bool matched = false;
        for (size_t k = 0; k < nk; k++) {
            if (keys[k].text_len == f->facts.text_len && heq(&keys[k].digest, &f->facts.text_hash)) {
                matched = true;
            }
        }
        WREQ(w, matched);
        if (i > 0) WREQ(w, cand_before(&cs->c[i - 1], c));
    }
    for (size_t j = 0; j < w->nf; j++) {
        const dfile *f = &w->f[j];
        if (f->is_head || f->foreign || !f->facts.has_text_key) continue;
        size_t k = 0;
        while (k < nk && keys[k].text_len != f->facts.text_len) k++;
        if (k == nk) {
            WREQ(w, f->facts.text_len > nr);                  /* key_lengths has all <= nr */
            continue;
        }
        if (!heq(&keys[k].digest, &f->facts.text_hash) || !dcomplete(w, &f->hash)) continue;
        bool found = false;
        for (size_t i = 0; i < cs->n; i++) found = found || heq(leaf_of(&cs->c[i]), &f->hash);
        WREQ(w, found);
    }
    return true;
}

/* A request for slot s: save the outgoing session, look up, load the best
 * candidate whose files read, touch.  Without one, prefill from text. */
static bool w_lookup(world *w, wsess *s) {
    int req[W_CAP];
    uint32_t nr = 0;
    uint32_t pick = rndn(w, 4);
    const wsess *src = pick == 1 ? &w->s[rndn(w, W_SESS)] : s;
    if (pick == 2 && s->n_hist) {
        memcpy(req, s->hist, s->n_hist * sizeof(int));
        nr = s->n_hist;
    } else if (pick == 3) {
        nr = 4 + rndn(w, W_TMPL_LEN - 3);
        memcpy(req, w->tmpl[rndn(w, W_TMPL)], nr * sizeof(int));
    } else {
        memcpy(req, src->tok, src->n * sizeof(int));
        nr = src->n;
    }
    for (uint32_t k = rndn(w, 20); k > 0 && nr < W_MAX_TOK; k--) req[nr++] = (int)rndn(w, 4);
    if (nr == 0) return true;
    if (s->n > 0 && chance(w, 1, 2) && !w_save(w, s, s->n, DS4_KVCHUNK_TRIGGER_EVICT)) {
        return false;
    }
    w->op = "lookup";

    size_t nk;
    uint64_t *lens = ds4_kvchunk_key_lengths(w->kc, nr, &nk);
    ds4_kvchunk_text_key *keys = malloc((nk + 1) * sizeof(*keys));
    for (size_t i = 0; i < nk; i++) {
        WREQ(w, lens[i] <= nr && (i == 0 || lens[i - 1] < lens[i]));
        bool exists = false;
        for (size_t j = 0; j < w->nf && !exists; j++) {
            const dfile *f = &w->f[j];
            exists = !f->is_head && !f->foreign && f->facts.has_text_key &&
                     f->facts.text_len == lens[i];
        }
        WREQ(w, exists);
        keys[i].text_len = lens[i];
        keys[i].digest = text_digest(req, lens[i]);
    }
    free(lens);
    ds4_kvchunk_candidates cs;
    ds4_kvchunk_lookup(w->kc, keys, nk, &cs);
    if (!w_check_candidates(w, nr, keys, nk, &cs)) return false;
    free(keys);

    bool loaded = false;
    for (size_t i = 0; i < cs.n && !loaded; i++) {
        const ds4_kvchunk_candidate *c = &cs.c[i];
        if (chance(w, 1, 8)) {                                  /* a file fails */
            w->n.fallbacks++;
            continue;
        }
        int ids[W_CAP];
        uint32_t ni = 0;
        for (size_t j = 0; j < c->n_path; j++) {
            const dfile *f = dchunk(w, &c->path[j]);
            WREQ(w, f);
            uint32_t len = f->facts.end - f->facts.start;
            WREQ(w, ni + len <= W_CAP);
            memcpy(ids + ni, f->ids, len * sizeof(int));
            ni += len;
        }
        WREQ(w, ni == c->match_end && ni <= nr && memcmp(ids, req, ni * sizeof(int)) == 0);
        if (chance(w, 1, 10)) {                                 /* corrupt ids are refused */
            size_t len = ds4_kvchunk_chain_len(s->ch);
            uint32_t at = rndn(w, ni);
            ids[at] ^= 0x40;
            WREQ(w, ds4_kvchunk_chain_adopt(w->kc, s->ch, c, ids, ni, err, sizeof(err)) ==
                    DS4_KVCHUNK_ERR_HASH_MISMATCH);
            WREQ(w, ds4_kvchunk_chain_len(s->ch) == len);
            ids[at] ^= 0x40;
            w->n.refused++;
        }
        WREQ(w, ds4_kvchunk_chain_adopt(w->kc, s->ch, c, ids, ni, err, sizeof(err)) == OK);
        memcpy(s->tok, req, nr * sizeof(int));
        s->n = nr;
        ds4_kvchunk_touch_list tl;
        WREQ(w, ds4_kvchunk_plan_touch_load(w->kc, c, w->clock, &tl) == OK);
        WREQ(w, tl.clock == w->clock);
        if (!w_touch_check(w, &tl)) return false;
        if (w->faults && tl.n > 0 && chance(w, 1, 20)) {
            w_touch_disk(w, &tl, rndn(w, (uint32_t)tl.n));
            ds4_kvchunk_touch_list_free(&tl);
            ds4_kvchunk_candidates_free(&cs);
            return w_crash(w);
        }
        w_touch_disk(w, &tl, tl.n);
        WREQ(w, ds4_kvchunk_touch_applied(w->kc, &tl, tl.n) == OK);
        ds4_kvchunk_touch_list_free(&tl);
        if (!w_path_touched(w, leaf_of(c), w->clock)) return false;
        if (c->n_load) {
            long hj = dfind(w, &c->path[c->n_load - 1], true);
            WREQ(w, hj >= 0 && w->f[hj].mtime >= w->clock);
        }
        w->n.loads++;
        loaded = true;
    }
    if (!loaded) {
        ds4_kvchunk_chain_reset(s->ch);
        memcpy(s->tok, req, nr * sizeof(int));
        s->n = nr;
        w->n.misses++;
    }
    ds4_kvchunk_candidates_free(&cs);
    return true;
}

/* The properties that hold after every step. */
static bool w_assert(world *w) {
    WREQ(w, ds4_kvchunk_check(w->kc, err, sizeof(err)));
    for (int i = 0; i < W_SESS; i++) {
        const wsess *s = &w->s[i];
        WREQ(w, ds4_kvchunk_chain_check(w->kc, s->ch, err, sizeof(err)));
        size_t len = ds4_kvchunk_chain_len(s->ch);
        for (size_t k = 0; k < len; k++) {
            ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, k);
            WREQ(w, dchunk(w, &cp.hash));                     /* no chain names a missing file */
        }
    }
    size_t chunks = 0, heads = 0;
    for (size_t i = 0; i < w->nf; i++) {
        const dfile *f = &w->f[i];
        ds4_kvchunk_entry e;
        WREQ(w, !f->short_file || f->foreign);              /* the scan dropped them */
        WREQ(w, ds4_kvchunk_get(w->kc, &f->hash, &e));       /* the index mirrors the disk */
        if (f->is_head) {
            heads++;
            WREQ(w, e.head.present && e.head.foreign == f->foreign);
            WREQ(w, e.head.bytes == f->size && e.head.last_use == f->mtime);
            continue;
        }
        chunks++;
        WREQ(w, e.chunk.foreign == f->foreign && e.chunk.bytes == f->size);
        WREQ(w, e.chunk.last_use == f->mtime);
        if (f->foreign) continue;
        const ds4_kvchunk_chunk *c = &f->facts;
        WREQ(w, heq(&e.chunk.parent, &c->parent) && e.chunk.start == c->start && e.chunk.end == c->end);
        WREQ(w, e.chunk.has_text_key == c->has_text_key && e.chunk.text_len == c->text_len);
        if (c->start == 0) continue;
        /* Rules 2 and 6 on the disk, against the parent file. */
        long j = dfind(w, &c->parent, false);
        if (j < 0 || !w->f[j].has_facts) continue;
        WREQ(w, w->f[j].facts.end == c->start);
        WREQ(w, w->f[j].mtime >= f->mtime);
    }
    ds4_kvchunk_stats st;
    ds4_kvchunk_stats_get(w->kc, &st);
    WREQ(w, st.entries == chunks && st.heads == heads);
    return true;
}

/* A client sends its conversation again after a restart: the lost tokens,
 * saved at the cuts the chain had.  A chunk the scan dropped is saved again
 * while its children are still on disk. */
static bool w_redo(world *w, wsess *s) {
    size_t crashes = w->n.crashes;
    memcpy(s->tok, s->hist, s->n_hist * sizeof(int));
    s->n = s->n_hist;
    ds4_kvchunk_chain_reset(s->ch);
    for (size_t k = 0; k < s->n_hist_cuts && w->n.crashes == crashes; k++) {
        if (!w_save(w, s, s->hist_cuts[k], DS4_KVCHUNK_TRIGGER_PREFILL_CUT) || !w_assert(w)) return false;
    }
    return true;
}

static uint32_t w_save_pos(world *w, const wsess *s) {
    uint32_t r = rndn(w, 10);
    if (r < 5 || s->n < 16) return s->n;                    /* a turn end */
    if (r < 9) return s->n / 16 * 16;                       /* a prefill cut */
    return 1 + rndn(w, s->n);
}

static bool w_step(world *w) {
    wsess *s = &w->s[rndn(w, W_SESS)];
    uint32_t op = rndn(w, 100);
    if (op < 19) {
        w->op = "extend";
        w_extend(w, s, 1 + rndn(w, 40));
    } else if (op < 22) {
        w->op = "redo";
        if (!w_redo(w, s)) return false;
    } else if (op < 28) {
        w->op = "rewind";
        s->n = rndn(w, s->n + 1);
    } else if (op < 34) {
        w->op = "replace";
        s->n = rndn(w, s->n + 1);
        w_extend(w, s, 1 + rndn(w, 30));
    } else if (op < 37) {
        w->op = "unrelated";
        s->n = 0;
        w_extend(w, s, rndn(w, 30));
    } else if (op < 39) {
        w->op = "copy";
        const wsess *o = &w->s[rndn(w, W_SESS)];
        memmove(s->tok, o->tok, o->n * sizeof(int));
        s->n = o->n;
    } else if (op < 62) {
        w->op = "save";
        static const ds4_kvchunk_trigger trig[] = {
            DS4_KVCHUNK_TRIGGER_TURN_END, DS4_KVCHUNK_TRIGGER_TURN_END,
            DS4_KVCHUNK_TRIGGER_PREFILL_CUT, DS4_KVCHUNK_TRIGGER_PREFILL_CUT,
            DS4_KVCHUNK_TRIGGER_SYSTEM_END, DS4_KVCHUNK_TRIGGER_EVICT,
            DS4_KVCHUNK_TRIGGER_SHUTDOWN,
        };
        if (!w_save(w, s, w_save_pos(w, s), trig[rndn(w, 7)])) return false;
    } else if (op < 76) {
        w->op = "lookup";
        if (!w_lookup(w, s)) return false;
    } else if (op < 83) {
        w->op = "reclaim";
        ds4_kvchunk_stats st;
        ds4_kvchunk_stats_get(w->kc, &st);
        bool cf, hf;
        /* Mostly a little over budget, sometimes far over. */
        uint64_t cb = rnd(w) % (st.chunk_bytes + 1), hb = rnd(w) % (st.head_bytes + 1);
        if (chance(w, 3, 4)) {
            cb = st.chunk_bytes - cb / 8;
            hb = st.head_bytes - hb / 8;
        }
        if (!w_reclaim(w, cb, hb, 0, 0, NULL, &cf, &hf)) return false;
    } else if (op < 85) {
        if (!w_crash(w)) return false;
    } else if (op < 95) {
        w->op = "clock";
        w->clock += 60ull * rndn(w, 4);
    } else if (op < 99) {
        w->op = "clock back";
        w->clock -= 60ull * (1 + rndn(w, 20));
    } else {
        w->op = "clock jump";
        w->clock += 3600ull * (1 + rndn(w, 48));
    }
    return w_assert(w);
}

/* Test 8. */
static bool test_random(uint64_t seed, long iters, wcount *total) {
    world w;
    w_init(&w, seed, true);
    bool ok = true;
    for (w.step = 0; w.step < iters && ok; w.step++) ok = w_step(&w);
    printf("test 8 seed %llu: %ld steps; saves new %zu same %zu exists %zu failed %zu; "
           "loads %zu fallbacks %zu misses %zu refused %zu; crashes %zu short %zu "
           "orphans %zu foreign %zu replaced %zu; victims %zu; raised clocks %zu; other root %zu; files at end %zu\n",
           (unsigned long long)seed, w.step, w.n.kind[NEW], w.n.kind[SAME], w.n.kind[EXISTS],
           w.n.failed, w.n.loads, w.n.fallbacks, w.n.misses, w.n.refused, w.n.crashes,
           w.n.shorts, w.n.orphans, w.n.foreign, w.n.replaced, w.n.victims, w.n.raised, w.n.other_root, w.nf);
    size_t *a = (size_t *)total, *b = (size_t *)&w.n;
    for (size_t i = 0; i < sizeof(wcount) / sizeof(size_t); i++) a[i] += b[i];
    w_free(&w);
    return ok;
}

/* ---- test 9: token-list changes, then saves ---- */

typedef struct {
    uint32_t cuts[64];
    size_t n;
    int ids[W_CAP];             /* the ids the model chain has hashed */
    uint32_t n_ids;
} t9_model;

/* The cuts after a save at p, derived here from the tokens alone. */
static void t9_apply(t9_model *m, const int *tok, uint32_t n, uint32_t p) {
    uint32_t lim = m->n_ids < n ? m->n_ids : n, common = 0;
    while (common < lim && m->ids[common] == tok[common]) common++;
    size_t k = 0;
    while (k < m->n && m->cuts[k] <= common) k++;
    uint32_t tip = k ? m->cuts[k - 1] : 0;
    if (p > tip) m->cuts[k++] = p;
    m->n = k;
    m->n_ids = k ? m->cuts[k - 1] : 0;
    memcpy(m->ids, tok, m->n_ids * sizeof(int));
}

static bool t9_check(world *w, wsess *s, const t9_model *m) {
    WREQ(w, ds4_kvchunk_chain_len(s->ch) == m->n);
    ds4_kvchunk_hash h = w->root;
    uint32_t prev = 0, ncat = 0;
    int cat[W_CAP];
    for (size_t i = 0; i < m->n; i++) {
        ds4_kvchunk_checkpoint cp = ds4_kvchunk_chain_at(s->ch, i);
        WREQ(w, cp.end == m->cuts[i]);
        const dfile *f = dchunk(w, &cp.hash);
        WREQ(w, f && f->facts.start == prev && heq(&f->facts.parent, &h));  /* start == parent end */
        memcpy(cat + ncat, f->ids, (f->facts.end - f->facts.start) * sizeof(int));
        ncat += f->facts.end - f->facts.start;
        h = ids_hash(&h, s->tok + prev, m->cuts[i] - prev);
        WREQ(w, heq(&h, &cp.hash));
        prev = m->cuts[i];
    }
    /* The stored ids, joined, are the tokens up to the last checkpoint. */
    WREQ(w, ncat == prev && prev <= s->n && memcmp(cat, s->tok, ncat * sizeof(int)) == 0);
    /* The names depend only on the ids and the cuts: a fresh index and
     * chain that saves at the same cuts gets the same names. */
    ds4_kvchunk *k2 = ds4_kvchunk_new(&w->root, test_hash, NULL);
    ds4_kvchunk_chain *c2 = ds4_kvchunk_chain_new();
    bool same = true;
    for (size_t i = 0; i < m->n && same; i++) {
        same = do_save(k2, c2, s->tok, s->n, m->cuts[i], false, 1, NULL) == OK &&
               hval(ds4_kvchunk_chain_at(c2, i).hash, ds4_kvchunk_chain_at(s->ch, i).hash);
    }
    ds4_kvchunk_chain_free(c2);
    ds4_kvchunk_free(k2);
    WREQ(w, same);
    return true;
}

static bool t9_save(world *w, wsess *s, t9_model *m, uint32_t p) {
    t9_apply(m, s->tok, s->n, p);
    return w_save(w, s, p, DS4_KVCHUNK_TRIGGER_TURN_END) && t9_check(w, s, m) && w_assert(w);
}

static void t9_set(wsess *s, uint32_t n, int base) {
    for (uint32_t i = 0; i < n; i++) s->tok[i] = base + (int)((i * 37u) % 101u);
    s->n = n;
}

static void t9_append(wsess *s, uint32_t k, int base) {
    for (uint32_t i = 0; i < k; i++) s->tok[s->n++] = base + (int)i;
}

static void test_token_changes(void) {
    world w;
    w_init(&w, 9, false);
    wsess *s = &w.s[0];
    t9_model m;
    memset(&m, 0, sizeof(m));
    int base90[W_CAP];
    ds4_kvchunk_save_plan sp;
    w.op = "t9 start";
    t9_set(s, 60, 1000);
    if (!t9_save(&w, s, &m, 20) || !t9_save(&w, s, &m, 45) || !t9_save(&w, s, &m, 60)) goto out;
    w.op = "t9 append";
    t9_append(s, 30, 2000);
    if (!t9_save(&w, s, &m, 75) || !t9_save(&w, s, &m, 90)) goto out;
    if (!t9_save(&w, s, &m, 90)) goto out;                     /* SAME */
    memcpy(base90, s->tok, 90 * sizeof(int));

    w.op = "t9 truncate";
    static const uint32_t at[] = {89, 76, 75, 74, 46, 45, 44, 21, 20, 19, 1, 0};
    for (size_t i = 0; i < sizeof(at) / sizeof(at[0]); i++) {
        memcpy(s->tok, base90, 90 * sizeof(int));
        s->n = 90;
        if (!t9_save(&w, s, &m, 90)) goto out;
        s->n = at[i];
        if (at[i] && !t9_save(&w, s, &m, at[i])) goto out;
        t9_append(s, 10, 3000 + 100 * (int)i);
        if (!t9_save(&w, s, &m, at[i] + 10)) goto out;
    }

    w.op = "t9 replace";
    memcpy(s->tok, base90, 90 * sizeof(int));
    s->n = 90;
    if (!t9_save(&w, s, &m, 90)) goto out;
    s->n = 50;
    t9_append(s, 25, 4000);
    if (!t9_save(&w, s, &m, 60) || !t9_save(&w, s, &m, 75)) goto out;

    w.op = "t9 unrelated";
    t9_set(s, 40, 5000);
    if (!t9_save(&w, s, &m, 40)) goto out;

    w.op = "t9 empty";
    s->n = 0;
    CHECK(ds4_kvchunk_plan_save(w.kc, s->ch, s->tok, 0, 0, &sp, err, sizeof(err)) == DS4_KVCHUNK_ERR_POSITION);
    CHECK(ds4_kvchunk_plan_save(w.kc, s->ch, s->tok, 0, 1, &sp, err, sizeof(err)) == DS4_KVCHUNK_ERR_POSITION);
    t9_append(s, 15, 6000);
    if (!t9_save(&w, s, &m, 15)) goto out;
    CHECK(w.n.kind[SAME] >= 4 && w.n.kind[NEW] >= 20);
out:
    w_free(&w);
}

/* What the hostile tests reached, over all seeds (checked in run_hostile). */
static size_t hostile_multi, hostile_rule6_runs, hostile_victims, hostile_stranded, hostile_head_victims;

/* ---- test 8b: a hostile directory ----
 *
 * The random world of test 8 writes only files a correct store writes.  This
 * world adds the chunks of a random forest in any order, with every kind of
 * bad link (wrong start, wrong cursor, a parent of a different end, a
 * parent that is the root or the chunk itself, an empty range, a short file,
 * a same-named chunk of other content, a foreign file), several chunks with
 * one text key, and last-use times that break rule 6.  A plain reference of
 * rules I1, I2, I3 and I6 says what each call must return and what a lookup
 * must offer; the module is never asked what it thinks. */

typedef struct {
    ds4_kvchunk_chunk c;
    ds4_kvchunk_head h;
} href;

typedef struct {
    uint64_t s;
    href r[96];
    size_t n;
} hforest;

static uint64_t hr(hforest *f) {
    f->s ^= f->s >> 12;
    f->s ^= f->s << 25;
    f->s ^= f->s >> 27;
    return f->s * 0x2545F4914F6CDD1Dull;
}

static uint32_t hn(hforest *f, uint32_t n) { return (uint32_t)((hr(f) >> 11) % n); }

static href *h_find(hforest *f, const ds4_kvchunk_hash *h) {
    for (size_t i = 0; i < f->n; i++) {
        if (heq(&f->r[i].c.hash, h)) return &f->r[i];
    }
    return NULL;
}

static href *h_readable(hforest *f, const ds4_kvchunk_hash *h) {
    href *r = h_find(f, h);
    return r && !r->c.foreign ? r : NULL;
}

static bool h_link(const ds4_kvchunk_chunk *p, const ds4_kvchunk_chunk *c) {
    return p->end == c->start && !memcmp(&p->end_cursor, &c->start_cursor, sizeof(p->end_cursor));
}

static bool h_same(const ds4_kvchunk_chunk *a, const ds4_kvchunk_chunk *b) {
    return a->foreign == b->foreign && heq(&a->parent, &b->parent) && a->start == b->start &&
           a->end == b->end && !memcmp(&a->start_cursor, &b->start_cursor, sizeof(a->start_cursor)) &&
           !memcmp(&a->end_cursor, &b->end_cursor, sizeof(a->end_cursor)) &&
           a->has_text_key == b->has_text_key && a->text_len == b->text_len &&
           heq(&a->text_hash, &b->text_hash) && a->bytes == b->bytes;
}

/* What add must return (rules 1 and 2), from the header alone. */
static ds4_kvchunk_status h_expect(hforest *f, const ds4_kvchunk_chunk *c, uint64_t declared) {
    if (!c->foreign && c->bytes != declared) return DS4_KVCHUNK_ERR_SHORT_FILE;
    href *old = h_find(f, &c->hash);
    if (old) return h_same(&old->c, c) ? OK : DS4_KVCHUNK_ERR_DUPLICATE;
    if (c->foreign) return OK;
    ds4_kvchunk_hash root = root_h();
    if (c->end <= c->start || heq(&c->parent, &c->hash) ||
        (c->start > 0 && heq(&c->parent, &root))) {
        return DS4_KVCHUNK_ERR_RANGE;
    }
    href *p = h_readable(f, &c->parent);
    if (p && !h_link(&p->c, c)) return DS4_KVCHUNK_ERR_PARENT_MISMATCH;
    for (size_t i = 0; i < f->n; i++) {
        if (!f->r[i].c.foreign && heq(&f->r[i].c.parent, &c->hash) && !h_link(c, &f->r[i].c)) {
            return DS4_KVCHUNK_ERR_PARENT_MISMATCH;
        }
    }
    return OK;
}

/* A chain is complete when each link back to a start-0 chunk of this root is
 * a readable chunk (I3). */
static bool h_complete(hforest *f, const ds4_kvchunk_hash *leaf) {
    ds4_kvchunk_hash root = root_h();
    const ds4_kvchunk_hash *h = leaf;
    const ds4_kvchunk_chunk *below = NULL;
    for (size_t steps = 0; steps <= f->n; steps++) {
        href *r = h_readable(f, h);
        if (!r || (below && !h_link(&r->c, below))) return false;
        if (r->c.start == 0) return heq(&r->c.parent, &root);
        below = &r->c;
        h = &r->c.parent;
    }
    return false;
}

static uint32_t h_head_end(hforest *f, const ds4_kvchunk_hash *leaf) {
    const ds4_kvchunk_hash *h = leaf;
    for (size_t steps = 0; steps <= f->n; steps++) {
        href *r = h_readable(f, h);
        if (!r) return 0;
        if (r->h.present && !r->h.foreign) return r->c.end;
        if (r->c.start == 0) return 0;
        h = &r->c.parent;
    }
    return 0;
}

/* Rule 6 on the reference: a readable parent older than a readable child. */
static bool h_rule6_broken(hforest *f) {
    for (size_t i = 0; i < f->n; i++) {
        const href *c = &f->r[i];
        if (c->c.foreign) continue;
        href *p = h_readable(f, &c->c.parent);
        if (p && p->c.last_use < c->c.last_use) return true;
    }
    return false;
}

#define H_NODES 40

static void test_hostile_index(uint64_t seed) {
    hforest f;
    memset(&f, 0, sizeof(f));
    f.s = seed * 0x9E3779B97F4A7C15ull + 99;
    for (int i = 0; i < 6; i++) hr(&f);
    const bool violate = hn(&f, 3) == 0;            /* a clock that breaks rule 6 */
    hostile_rule6_runs += violate;
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_hash root = root_h();
    /* The forest: node i's parent is the root or an earlier node. */
    ds4_kvchunk_chunk node[H_NODES + 1];
    for (int i = 1; i <= H_NODES; i++) {
        int par = hn(&f, 4) == 0 ? 0 : (int)hn(&f, (uint32_t)i);
        uint32_t start = par ? node[par].end : 0;
        uint32_t end = start + 1 + (uint32_t)(i % 4);
        ds4_kvchunk_hash ph = par ? node[par].hash : root;
        const uint64_t key_len = hn(&f, 4) == 0 ? 0 : 3 + 2 * (uint64_t)hn(&f, 3);
        node[i] = mk((uint64_t)i + 5000, ph, start, end, key_len, 0);
        if (key_len) node[i].text_hash = skey(key_len, (int)hn(&f, 2));
        node[i].last_use = violate ? 1000 + hn(&f, 9000) : 9000 - 4 * (uint64_t)start - (uint64_t)(i % 4);
    }
    size_t counts[3] = {0, 0, 0};
    for (int round = 0; round < 3; round++) {
        int order[H_NODES];
        for (int i = 0; i < H_NODES; i++) order[i] = i + 1;
        for (int i = H_NODES - 1; i > 0; i--) {
            int j = (int)hn(&f, (uint32_t)i + 1), t = order[i];
            order[i] = order[j];
            order[j] = t;
        }
        for (int k = 0; k < H_NODES; k++) {
            ds4_kvchunk_chunk c = node[order[k]];
            uint64_t declared = c.bytes;
            /* One fault at a time, mostly in the first round. */
            unsigned fault = round == 0 ? hn(&f, 14) : (hn(&f, 8) == 0 ? hn(&f, 14) : 0);
            switch (fault) {
            case 1: c.start += 1; c.start_cursor = cur(c.start); break;
            case 2: c.start_cursor = cur(c.start + 9); break;
            case 3: c.end_cursor = cur(c.end + 9); break;
            case 4: c.end += 1; c.end_cursor = cur(c.end); break;
            case 5: c.parent = root; break;
            case 6: c.parent = c.hash; break;
            case 7: c.end = c.start; c.end_cursor = c.start_cursor; break;
            case 8: declared = c.bytes + 1; break;
            case 9: c.foreign = true; c.has_text_key = false; c.text_len = 0;
                    memset(&c.text_hash, 0, sizeof(c.text_hash)); break;
            case 10: c.has_text_key = true; c.text_len = 77; c.text_hash = skey(77, 0); break;
            case 11: c.bytes += 10; declared = c.bytes; break;                /* other size */
            default: break;
            }
            if (c.foreign) {
                memset(&c.parent, 0, sizeof(c.parent));
                c.start = c.end = 0;
                memset(&c.start_cursor, 0, sizeof(c.start_cursor));
                memset(&c.end_cursor, 0, sizeof(c.end_cursor));
            }
            ds4_kvchunk_status want = h_expect(&f, &c, declared);
            ds4_kvchunk_status got = ds4_kvchunk_add(kc, &c, declared, err, sizeof(err));
            if (got != want) {
                fprintf(stderr, "hostile seed %llu: add %s gave %s, wanted %s\n",
                        (unsigned long long)seed, "node", ds4_kvchunk_status_name(got),
                        ds4_kvchunk_status_name(want));
            }
            CHECK(got == want);
            counts[got == OK ? 0 : got == DS4_KVCHUNK_ERR_PARENT_MISMATCH ? 1 : 2]++;
            if (want == OK && !h_find(&f, &c.hash)) f.r[f.n++] = (href){.c = c};
            /* A rejected add leaves no trace; an accepted one is found. */
            ds4_kvchunk_entry e;
            CHECK(ds4_kvchunk_get(kc, &c.hash, &e) == (h_find(&f, &c.hash) != NULL));
            if (hn(&f, 6) == 0 && f.n) {
                /* Heads: a readable head is never replaced (I1). */
                href *r = &f.r[hn(&f, (uint32_t)f.n)];
                if (!r->c.foreign) {
                    uint64_t hb = 50 + 10 * hn(&f, 3);
                    ds4_kvchunk_status hw = r->h.present ? (hb == r->h.bytes ? OK : DS4_KVCHUNK_ERR_DUPLICATE) : OK;
                    ds4_kvchunk_status hg = head(kc, &r->c.hash, hb, 100 + hn(&f, 50));
                    CHECK(hg == hw);
                    if (hg == OK && !r->h.present) r->h = (ds4_kvchunk_head){true, false, hb, 0};
                    if (hg == OK && r->h.present && !r->h.bytes) r->h.bytes = hb;
                }
            }
            if (hn(&f, 12) == 0 && f.n) {
                /* A chunk's file is deleted: its children stay and become unreachable. */
                size_t i = hn(&f, (uint32_t)f.n);
                ds4_kvchunk_hash h = f.r[i].c.hash;
                CHECK(ds4_kvchunk_remove(kc, &h) == OK);
                f.r[i] = f.r[--f.n];
                CHECK(ds4_kvchunk_remove(kc, &h) == DS4_KVCHUNK_ERR_NOT_FOUND);
            }
            /* The check sees exactly a broken rule 6 (I7), and nothing else. */
            bool ok = ds4_kvchunk_check(kc, err, sizeof(err));
            if (ok == h_rule6_broken(&f)) fprintf(stderr, "hostile seed %llu: check %d, rule 6 broken %d (%s)\n",
                                                  (unsigned long long)seed, ok, h_rule6_broken(&f), err);
            CHECK(ok == !h_rule6_broken(&f));
        }
        /* Lookups: every complete chain with an offered key, each once. */
        for (int q = 0; q < 6; q++) {
            ds4_kvchunk_text_key keys[8];
            size_t nk = 1 + hn(&f, 8);
            for (size_t i = 0; i < nk; i++) {
                keys[i] = tkey(3 + 2 * (uint64_t)hn(&f, 3), (int)hn(&f, 2));
                if (hn(&f, 9) == 0) keys[i] = tkey(77, 0);
            }
            ds4_kvchunk_candidates cs;
            ds4_kvchunk_lookup(kc, keys, nk, &cs);
            size_t want = 0;
            for (size_t i = 0; i < f.n; i++) {
                const ds4_kvchunk_chunk *c = &f.r[i].c;
                bool offered = false;
                for (size_t k = 0; k < nk; k++) {
                    offered |= c->has_text_key && c->text_len == keys[k].text_len &&
                               heq(&c->text_hash, &keys[k].digest);
                }
                if (!c->foreign && offered && h_complete(&f, &c->hash)) {
                    want++;
                    size_t at = cs.n;
                    for (size_t j = 0; j < cs.n; j++) {
                        if (heq(&cs.c[j].path[cs.c[j].n_path - 1], &c->hash)) at = j;
                    }
                    CHECK(at < cs.n);
                    if (at < cs.n) {
                        CHECK(cs.c[at].match_end == c->end && cs.c[at].text_len == c->text_len);
                        CHECK(cs.c[at].head_end == h_head_end(&f, &c->hash));
                        CHECK(heq(&cs.c[at].path[0], &cs.c[at].path[0]) && cs.c[at].n_path >= 1);
                    }
                }
            }
            CHECK(cs.n == want);                       /* no match without a key or a chain */
            hostile_multi += cs.n >= 2;
            for (size_t j = 1; j < cs.n; j++) {        /* best first */
                CHECK(cs.c[j - 1].head_end > cs.c[j].head_end ||
                      (cs.c[j - 1].head_end == cs.c[j].head_end &&
                       cs.c[j - 1].text_len >= cs.c[j].text_len));
            }
            for (size_t j = 0; j < cs.n; j++) {        /* a path is a chain of the index */
                CHECK(cs.c[j].n_path >= 1 && cs.c[j].n_load <= cs.c[j].n_path);
                CHECK(h_complete(&f, &cs.c[j].path[cs.c[j].n_path - 1]));
            }
            ds4_kvchunk_candidates_free(&cs);
        }
    }
    CHECK(counts[0] > 40 && counts[1] > 0 && counts[2] > 0);   /* each kind of answer happened */
    ds4_kvchunk_free(kc);
}

/* ---- test 8c: reclaim over a clock that breaks rule 6 ----
 *
 * Real chains built by saves, then chunks that a scan could find with a
 * last-use time newer than their parent's.  The reclaim must still never
 * take a protected chunk, must take the oldest first and stop at the first
 * that makes room, and must report each victim that leaves a child behind.
 * The reference reads the index only through ds4_kvchunk_get. */
#define R_CHAINS 5
#define R_MAX 80

typedef struct {
    ds4_kvchunk_hash h[R_MAX];
    size_t n;
} hlist;

static void hl_add(hlist *l, const ds4_kvchunk_hash *h) {
    for (size_t i = 0; i < l->n; i++) {
        if (heq(&l->h[i], h)) return;
    }
    if (l->n < R_MAX) l->h[l->n++] = *h;
}

static bool hl_has(const hlist *l, const ds4_kvchunk_hash *h) {
    for (size_t i = 0; i < l->n; i++) {
        if (heq(&l->h[i], h)) return true;
    }
    return false;
}

static void test_reclaim_with_broken_rule6(uint64_t seed) {
    hforest f = {.s = seed * 0xD1B54A32D192ED03ull + 7};
    for (int i = 0; i < 6; i++) hr(&f);
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch[R_CHAINS];
    int *tok[R_CHAINS];
    hlist all = {.n = 0};
    uint64_t clock = 100;
    for (int c = 0; c < R_CHAINS; c++) {
        ch[c] = ds4_kvchunk_chain_new();
        tok[c] = seq(120, 10000 * (c + 1) + (int)hn(&f, 3));
        if (c == 1) memcpy(tok[1], tok[0], 40 * sizeof(int));     /* a fork shares a prefix */
        uint32_t p = 0;
        for (int k = 0; k < 4; k++) {
            p += 10 + hn(&f, 15);
            clock += hn(&f, 4) == 0 ? 0 : hn(&f, 30);
            CHECK(do_save(kc, ch[c], tok[c], 120, p, hn(&f, 3) != 0, clock, NULL) == OK);
            for (size_t i = 0; i < ds4_kvchunk_chain_len(ch[c]); i++) {
                ds4_kvchunk_hash h = ds4_kvchunk_chain_at(ch[c], i).hash;
                hl_add(&all, &h);
            }
        }
        if (hn(&f, 2)) {
            ds4_kvchunk_hash tip = tip_of(ch[c]);
            head(kc, &tip, 40, clock);
        }
    }
    CHECK(ok_check(kc));
    /* A child that a scan finds newer than its parent: rule 6 is broken. */
    int broken = 0;
    for (int c = 0; c < R_CHAINS; c++) {
        if (hn(&f, 2)) continue;
        ds4_kvchunk_hash t = tip_of(ch[c]);
        ds4_kvchunk_entry e;
        CHECK(ds4_kvchunk_get(kc, &t, &e));
        const uint32_t base = e.chunk.end;
        int *ext = seq(base + 6, 10000 * (c + 1));
        memcpy(ext, tok[c], base * sizeof(int));
        ds4_kvchunk_chunk kid = real(ext, base, base + 6, &t, e.chunk.last_use + 1 + hn(&f, 50));
        CHECK(add(kc, &kid) == OK);
        hl_add(&all, &kid.hash);
        broken++;
        free(ext);
    }
    CHECK(ds4_kvchunk_check(kc, err, sizeof(err)) == (broken == 0));    /* I7 sees it */

    size_t victims_seen = 0, stranded_seen = 0;
    for (int round = 0; round < 16; round++) {
        const ds4_kvchunk_chain *live[R_CHAINS];
        size_t n_live = 0;
        for (int c = 0; c < R_CHAINS; c++) {
            if (hn(&f, 3) == 0) live[n_live++] = ch[c];
        }
        /* The pending save: none, or an existing chunk. */
        ds4_kvchunk_save_plan pend;
        memset(&pend, 0, sizeof(pend));
        ds4_kvchunk_save_plan *pp = NULL;
        ds4_kvchunk_hash pend_hash;
        if (hn(&f, 3) == 0 && all.n) {
            pend_hash = all.h[hn(&f, (uint32_t)all.n)];
            ds4_kvchunk_entry pe;
            CHECK(ds4_kvchunk_get(kc, &pend_hash, &pe));
            if (hn(&f, 2)) {
                pend.kind = EXISTS;
                pend.hash = pend_hash;
                pend.parent = pe.chunk.parent;
                pend.start = pe.chunk.start;
                pend.end = pe.chunk.end;
            } else {
                /* A new chunk on top of pend_hash: its parent's chain is protected. */
                pend.kind = NEW;
                pend.hash = hnum(900000 + (uint64_t)round);
                pend.parent = pend_hash;
                pend.start = pe.chunk.end;
                pend.end = pe.chunk.end + 5;
            }
            pp = &pend;
        }
        ds4_kvchunk_stats st;
        ds4_kvchunk_stats_get(kc, &st);
        ds4_kvchunk_budget b = {st.chunk_bytes ? hn(&f, (uint32_t)st.chunk_bytes) : 0,
                                hn(&f, 3) == 0 ? 0 : 1 + hn(&f, 120), hn(&f, 400), hn(&f, 60)};
        ds4_kvchunk_reclaim r;
        ds4_kvchunk_plan_reclaim(kc, &b, live, n_live, pp, &r);

        /* Protected: the live chains, the pending chunk and its ancestors (I10). */
        hlist prot = {.n = 0};
        for (size_t i = 0; i < n_live; i++) {
            for (size_t k = 0; k < ds4_kvchunk_chain_len(live[i]); k++) {
                ds4_kvchunk_hash h = ds4_kvchunk_chain_at(live[i], k).hash;
                hl_add(&prot, &h);
            }
        }
        if (pp) {
            ds4_kvchunk_hash h = pend_hash;   /* the target itself (EXISTS), or its parent (NEW) */
            for (size_t guard = 0; guard < 40; guard++) {
                ds4_kvchunk_entry pe;
                if (!ds4_kvchunk_get(kc, &h, &pe)) break;
                hl_add(&prot, &h);
                if (pe.chunk.start == 0) break;
                h = pe.chunk.parent;
            }
        }
        uint64_t kept = 0;
        ds4_kvchunk_entry e, u;
        for (size_t j = 0; j < all.n; j++) {
            if (hl_has(&prot, &all.h[j]) && ds4_kvchunk_get(kc, &all.h[j], &e)) kept += e.chunk.bytes;
        }
        const bool fits_now = st.chunk_bytes + b.incoming_chunk <= b.chunk_budget;
        CHECK(r.chunks_fit == (fits_now || kept + b.incoming_chunk <= b.chunk_budget));

        hlist gone_chunks = {.n = 0};
        uint64_t gone = 0, head_gone = 0;
        for (size_t i = 0; i < r.n; i++) {
            CHECK(ds4_kvchunk_get(kc, &r.v[i].hash, &e));
            if (r.v[i].chunk) {
                CHECK(!hl_has(&prot, &r.v[i].hash));
                hl_add(&gone_chunks, &r.v[i].hash);
                gone += e.chunk.bytes;
                if (e.head.present) head_gone += e.head.bytes;
            }
        }
        for (size_t i = 0; i < r.n; i++) {
            ds4_kvchunk_get(kc, &r.v[i].hash, &e);
            if (r.v[i].chunk) continue;
            CHECK(e.head.present);                                 /* a head victim has a head */
            CHECK(!pp || pend.kind != EXISTS || !heq(&r.v[i].hash, &pend_hash));   /* not the target's */
            CHECK(!hl_has(&gone_chunks, &r.v[i].hash));            /* its chunk did not leave too */
            head_gone += e.head.bytes;
        }
        /* The order, and the stop at the first victim that makes room. */
        const ds4_kvchunk_hash *youngest = NULL;
        for (size_t i = 0; i < r.n; i++) {
            if (!r.v[i].chunk) continue;
            ds4_kvchunk_get(kc, &r.v[i].hash, &e);
            for (size_t j = 0; j < all.n; j++) {
                if (hl_has(&gone_chunks, &all.h[j]) || hl_has(&prot, &all.h[j])) continue;
                if (!ds4_kvchunk_get(kc, &all.h[j], &u)) continue;
                CHECK(e.chunk.last_use < u.chunk.last_use ||
                      (e.chunk.last_use == u.chunk.last_use && e.chunk.end >= u.chunk.end));
            }
            if (!youngest) {
                youngest = &r.v[i].hash;
            } else {
                ds4_kvchunk_entry y;
                ds4_kvchunk_get(kc, youngest, &y);
                if (e.chunk.last_use > y.chunk.last_use ||
                    (e.chunk.last_use == y.chunk.last_use && e.chunk.end < y.chunk.end)) {
                    youngest = &r.v[i].hash;
                }
            }
        }
        if (youngest) {
            ds4_kvchunk_get(kc, youngest, &e);
            CHECK(r.chunks_fit && !fits_now);
            CHECK(st.chunk_bytes - gone + b.incoming_chunk <= b.chunk_budget);   /* it made room */
            CHECK(st.chunk_bytes - gone + e.chunk.bytes + b.incoming_chunk > b.chunk_budget ||
                  e.chunk.bytes == 0);                                           /* and stopped */
        } else {
            CHECK(!r.chunks_fit || fits_now);
        }
        /* Heads: a head of a chunk that leaves goes with it; the pending target's
         * head is never taken; the rest go oldest first until the new head fits. */
        uint64_t pend_head = 0, chunk_heads_gone = 0;
        if (pp && pend.kind == EXISTS && ds4_kvchunk_get(kc, &pend_hash, &e) && e.head.present) {
            pend_head = e.head.bytes;
        }
        for (size_t j = 0; j < all.n; j++) {
            if (hl_has(&gone_chunks, &all.h[j]) && ds4_kvchunk_get(kc, &all.h[j], &e) && e.head.present) {
                chunk_heads_gone += e.head.bytes;
            }
        }
        CHECK(r.heads_fit == (st.head_bytes - chunk_heads_gone + b.incoming_head <= b.head_budget ||
                              pend_head + b.incoming_head <= b.head_budget));
        if (r.heads_fit) CHECK(st.head_bytes - head_gone + b.incoming_head <= b.head_budget);
        if (!r.heads_fit) {
            for (size_t i = 0; i < r.n; i++) CHECK(r.v[i].chunk);      /* no head victims then */
        }
        const ds4_kvchunk_hash *young_head = NULL;
        for (size_t i = 0; i < r.n; i++) {
            if (r.v[i].chunk) continue;
            ds4_kvchunk_get(kc, &r.v[i].hash, &e);
            for (size_t j = 0; j < all.n; j++) {
                if (hl_has(&gone_chunks, &all.h[j]) || !ds4_kvchunk_get(kc, &all.h[j], &u) ||
                    !u.head.present) {
                    continue;
                }
                bool is_victim = false;
                for (size_t k = 0; k < r.n; k++) is_victim |= !r.v[k].chunk && heq(&r.v[k].hash, &all.h[j]);
                if (is_victim || (pp && pend.kind == EXISTS && heq(&all.h[j], &pend_hash))) continue;
                CHECK(e.head.last_use < u.head.last_use ||
                      (e.head.last_use == u.head.last_use && e.chunk.end >= u.chunk.end));
            }
            if (!young_head) {
                young_head = &r.v[i].hash;
            } else {
                ds4_kvchunk_entry y;
                ds4_kvchunk_get(kc, young_head, &y);
                if (e.head.last_use > y.head.last_use ||
                    (e.head.last_use == y.head.last_use && e.chunk.end < y.chunk.end)) {
                    young_head = &r.v[i].hash;
                }
            }
        }
        if (young_head) {
            ds4_kvchunk_get(kc, young_head, &e);                     /* and it stopped */
            CHECK(st.head_bytes - head_gone + e.head.bytes + b.incoming_head > b.head_budget);
        }
        /* Stranded: each chunk victim with a child that stays (I7). */
        size_t stranded = 0;
        for (size_t i = 0; i < r.n; i++) {
            if (!r.v[i].chunk) continue;
            bool left = false;
            for (size_t j = 0; j < all.n; j++) {
                if (hl_has(&gone_chunks, &all.h[j]) || !ds4_kvchunk_get(kc, &all.h[j], &u)) continue;
                left |= heq(&u.chunk.parent, &r.v[i].hash);
            }
            stranded += left;
        }
        CHECK(r.stranded == stranded);
        victims_seen += r.n;
        stranded_seen += stranded;
        hostile_victims += r.n;
        hostile_stranded += stranded;
        for (size_t i = 0; i < r.n; i++) hostile_head_victims += !r.v[i].chunk;
        ds4_kvchunk_reclaim_free(&r);
    }
    if (!broken) CHECK(stranded_seen == 0);          /* rule 6 holds: no victim strands a child */
    if (seed == 1) CHECK(victims_seen > 0);
    for (int c = 0; c < R_CHAINS; c++) {
        ds4_kvchunk_chain_free(ch[c]);
        free(tok[c]);
    }
    ds4_kvchunk_free(kc);
}

/* ---- test 8d: a commit without the touch ----
 *
 * A caller that forgets to touch the parent, or touches it to another clock,
 * or commits a chunk that already has newer children, gets ERR_CLOCK and
 * nothing changes (I7).  Any other commit is accepted and records the clock. */
static void test_commit_without_touch(uint64_t seed) {
    hforest f = {.s = seed * 0xA24BAED4963EE407ull + 3};
    for (int i = 0; i < 6; i++) hr(&f);
    ds4_kvchunk *kc = mkkc();
    ds4_kvchunk_chain *ch = ds4_kvchunk_chain_new();
    int *t = seq(200, 3000);
    uint64_t clock = 1000;
    size_t errors = 0, accepted = 0;
    uint32_t lost_end = 0;
    hlist seen = {.n = 0};
    for (int step = 0; step < 60; step++) {
        ds4_kvchunk_save_plan sp;
        uint32_t tip = ds4_kvchunk_chain_len(ch) ? ds4_kvchunk_chain_at(ch, ds4_kvchunk_chain_len(ch) - 1).end : 0;
        if (tip >= 190) {
            ds4_kvchunk_chain_reset(ch);
            tip = 0;
        }
        uint32_t p = tip + 1 + hn(&f, 8);
        if (lost_end && tip == 0) p = lost_end;
        lost_end = 0;
        CHECK(ds4_kvchunk_plan_save(kc, ch, t, 200, p, &sp, err, sizeof(err)) == OK);
        if (sp.kind != NEW) {
            CHECK(ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, NULL, 0, err, sizeof(err)) == OK);
            continue;
        }
        uint64_t c = clock + hn(&f, 60) - (hn(&f, 4) == 0 ? 40 : 0);
        ds4_kvchunk_entry pe;
        bool have_parent = sp.start > 0 && ds4_kvchunk_get(kc, &sp.parent, &pe);
        bool touch_first = hn(&f, 2) == 0;
        if (touch_first) {
            ds4_kvchunk_touch_list tl;
            CHECK(ds4_kvchunk_plan_touch_save(kc, &sp, c, &tl) == OK);
            CHECK(ds4_kvchunk_touch_applied(kc, &tl, tl.n) == OK);
            c = tl.clock;
            ds4_kvchunk_touch_list_free(&tl);
        }
        ds4_kvchunk_chunk_facts facts = facts_for(t, sp.start, sp.end, hn(&f, 2) != 0);
        ds4_kvchunk_stats before, after;
        ds4_kvchunk_stats_get(kc, &before);
        size_t chain_before = ds4_kvchunk_chain_len(ch);
        const bool parent_old = have_parent && ds4_kvchunk_get(kc, &sp.parent, &pe) && pe.chunk.last_use < c;
        /* A chunk saved again below children that a scan found: not older. */
        uint64_t newest_kid = 0;
        for (size_t i = 0; i < seen.n; i++) {
            ds4_kvchunk_entry ke;
            if (ds4_kvchunk_get(kc, &seen.h[i], &ke) && heq(&ke.chunk.parent, &sp.hash) &&
                ke.chunk.last_use > newest_kid) {
                newest_kid = ke.chunk.last_use;
            }
        }
        const bool kid_newer = newest_kid > c;
        ds4_kvchunk_status st = ds4_kvchunk_commit_save(kc, ch, t, 200, &sp, &facts, c, err, sizeof(err));
        ds4_kvchunk_stats_get(kc, &after);
        if (parent_old || kid_newer) {
            CHECK(st == DS4_KVCHUNK_ERR_CLOCK);                    /* rule 6: touch first */
            CHECK(after.entries == before.entries && ds4_kvchunk_chain_len(ch) == chain_before);
            errors++;
        } else {
            CHECK(st == OK);
            CHECK(after.entries == before.entries + 1);
            ds4_kvchunk_entry ne;
            CHECK(ds4_kvchunk_get(kc, &sp.hash, &ne) && ne.chunk.last_use == c);
            accepted++;
            hl_add(&seen, &sp.hash);
        }
        CHECK(ok_check(kc));
        clock = c;
        /* The first chunk of the chain is lost, as a scan drops a short file;
         * the children stay.  The chain is rebuilt up to it, and saved again. */
        if (ds4_kvchunk_chain_len(ch) >= 2 && hn(&f, 6) == 0) {
            ds4_kvchunk_hash first = ds4_kvchunk_chain_at(ch, 0).hash;
            lost_end = ds4_kvchunk_chain_at(ch, 0).end;
            CHECK(ds4_kvchunk_remove(kc, &first) == OK);
            ds4_kvchunk_chain_reset(ch);
            clock -= hn(&f, 50);                                   /* and the clock stepped back */
        }
    }
    CHECK(accepted > 5);
    if (seed == 1) CHECK(errors > 0);
    ds4_kvchunk_chain_free(ch);
    free(t);
    ds4_kvchunk_free(kc);
}

static void run_hostile(void) {
    for (uint64_t s = 1; s <= 200; s++) {
        test_hostile_index(s);
        test_reclaim_with_broken_rule6(s);
        test_commit_without_touch(s);
    }
    /* The seeds must reach what the tests are for. */
    CHECK(hostile_multi > 100 && hostile_rule6_runs > 20);
    CHECK(hostile_victims > 500 && hostile_stranded > 20 && hostile_head_victims > 20);
}

int main(int argc, char **argv) {
    uint64_t seed = 0;
    bool one_seed = false, hostile_only = false;
    long iters = 5000;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
            one_seed = true;
        } else if (strcmp(argv[i], "--hostile-only") == 0) {
            hostile_only = true;                 /* tests 8b to 8d alone */
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = strtol(argv[++i], NULL, 0);
        } else {
            fprintf(stderr, "usage: %s [--seed N] [--iters N] [--hostile-only]\n", argv[0]);
            return 2;
        }
    }
    if (iters <= 0) {
        fprintf(stderr, "test_kvchunk_core: --iters must be positive\n");
        return 2;
    }

    if (hostile_only) {                         /* tests 8b to 8d alone */
        run_hostile();
        if (failures) return 1;
        printf("test_kvchunk_core: hostile ok\n");
        return 0;
    }
    test_add_and_get();
    test_add_rejects();
    test_heads();
    test_remove_and_paths();
    test_key_lengths();
    test_save_kinds();
    test_failed_write();
    test_commit_errors();
    test_derive();
    test_want_head();
    test_lookup();
    test_adopt_and_touch();
    test_reclaim();
    test_status_names();
    test_token_hash();
    test_token_changes();
    run_hostile();

    wcount total;
    memset(&total, 0, sizeof(total));
    if (one_seed) {
        test_random(seed, iters, &total);
    } else {
        for (uint64_t s = 1; s <= 8; s++) test_random(s, iters, &total);
        /* The fixed seeds reach every path of the model. */
        CHECK(total.kind[NEW] && total.kind[SAME] && total.kind[EXISTS] && total.failed);
        CHECK(total.loads && total.fallbacks && total.misses && total.refused);
        CHECK(total.crashes && total.shorts && total.orphans && total.foreign);
        CHECK(total.replaced && total.victims && total.raised && total.other_root);
    }

    if (failures) {
        fprintf(stderr, "test_kvchunk_core: %d failures\n", failures);
        return 1;
    }
    printf("test_kvchunk_core: ok\n");
    return 0;
}
