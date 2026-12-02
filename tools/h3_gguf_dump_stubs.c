/* CPU-only link stubs for tools/h3_gguf_dump: the CPU expand path never
 * invokes Metal binding, so no-op returns are safe. Keep separate from the
 * real h3_gguf_metal.m to avoid pulling Metal frameworks into the oracle tool. */
#include <stddef.h>
typedef struct h3_gguf h3_gguf_t;
typedef struct h3_gguf_entry h3_gguf_entry_t;
typedef struct h3_gguf_metal_weight h3_gguf_metal_weight_t;
extern int h3_gguf_kernel_lookup(const char *type_name);
extern h3_gguf_metal_weight_t *h3_gguf_metal_weight_bind(h3_gguf_t *g,
    const h3_gguf_entry_t *e, char *err, size_t errlen);
extern h3_gguf_metal_weight_t *h3_gguf_metal_weight_bind_copy(h3_gguf_t *g,
    const h3_gguf_entry_t *e, char *err, size_t errlen);
int h3_gguf_kernel_lookup(const char *type_name) { (void)type_name; return -1; }
h3_gguf_metal_weight_t *h3_gguf_metal_weight_bind(h3_gguf_t *g,
    const h3_gguf_entry_t *e, char *err, size_t errlen) {
    (void)g; (void)e; if (err && errlen) err[0] = 0; return NULL;
}
h3_gguf_metal_weight_t *h3_gguf_metal_weight_bind_copy(h3_gguf_t *g,
    const h3_gguf_entry_t *e, char *err, size_t errlen) {
    (void)g; (void)e; if (err && errlen) err[0] = 0; return NULL;
}
