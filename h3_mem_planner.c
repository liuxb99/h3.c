#include "h3_mem_planner.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define GIB (1024.0 * 1024.0 * 1024.0)

/* Governor policy constants mirrored from the调度 contract (read-only
 * consumer): heavy work is admitted only while free+inactive stays above
 * 10 % of physical memory and swap usage stays below 25 GiB. */
#define RGOV_HEAVY_AVAIL_FLOOR 0.10
#define RGOV_HEAVY_SWAP_LIMIT_GIB 25.0
#define RGOV_DEFAULT_URL "http://127.0.0.1:8095/status"
#define RGOV_TOKEN_FILE "/Users/cyliu99/AI/workbench/governor/rgov.json"

static double scan_number(const char *json, const char *key, int *found) {
    char pattern[48];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *at = strstr(json, pattern);
    if (found) *found = at != NULL;
    if (!at) return 0.0;
    at += strlen(pattern);
    while (*at && isspace((unsigned char)*at)) at++;
    return strtod(at, NULL);
}

static int load_governor_token(char *token, size_t token_size) {
    const char *env = getenv("H3_RGOV_TOKEN");
    if (env && *env) {
        snprintf(token, token_size, "%s", env);
        return 1;
    }
    const char *path = getenv("H3_RGOV_CONFIG");
    if (!path || !*path) path = RGOV_TOKEN_FILE;
    FILE *file = fopen(path, "r");
    if (!file) return 0;
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), file)) {
        const char *at = strstr(line, "\"token\"");
        if (!at) continue;
        at = strchr(at + 7, ':');
        if (!at) continue;
        at = strchr(at, '"');
        if (!at) continue;
        at++;
        size_t index = 0;
        while (*at && *at != '"' && index + 1 < token_size)
            token[index++] = *at++;
        token[index] = '\0';
        found = index > 0;
        break;
    }
    fclose(file);
    return found;
}

static int http_get(const char *url, const char *token, char *body,
                    size_t body_size, char *error, size_t error_size) {
    char host[128], path[256], port[16];
    if (strncmp(url, "http://", 7) != 0) {
        snprintf(error, error_size, "only plain http:// governor urls supported");
        return 0;
    }
    const char *rest = url + 7;
    const char *slash = strchr(rest, '/');
    const char *colon = strchr(rest, ':');
    size_t host_len;
    if (slash && colon && colon < slash) {
        host_len = (size_t)(colon - rest);
        snprintf(port, sizeof(port), "%.*s", (int)(slash - colon - 1), colon + 1);
    } else {
        host_len = slash ? (size_t)(slash - rest) : strlen(rest);
        snprintf(port, sizeof(port), "80");
    }
    if (host_len == 0 || host_len >= sizeof(host)) {
        snprintf(error, error_size, "bad governor url: %s", url);
        return 0;
    }
    snprintf(host, sizeof(host), "%.*s", (int)host_len, rest);
    snprintf(path, sizeof(path), "%s", slash ? slash : "/");
    struct addrinfo hints = {0}, *addresses = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &addresses) != 0 || !addresses) {
        snprintf(error, error_size, "governor host lookup failed: %s", host);
        return 0;
    }
    int fd = -1;
    for (struct addrinfo *address = addresses; address; address = address->ai_next) {
        fd = socket(address->ai_family, address->ai_socktype,
                    address->ai_protocol);
        if (fd < 0) continue;
        struct timeval timeout = {5, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        if (connect(fd, address->ai_addr, address->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(addresses);
    if (fd < 0) {
        snprintf(error, error_size, "governor unreachable at %s", url);
        return 0;
    }
    char request[1024];
    if (token && *token)
        snprintf(request, sizeof(request),
                 "GET %s HTTP/1.1\r\nHost: %s\r\nAuthorization: Bearer %s\r\n"
                 "Connection: close\r\nAccept: */*\r\n\r\n", path, host, token);
    else
        snprintf(request, sizeof(request),
                 "GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n"
                 "Accept: */*\r\n\r\n", path, host);
    size_t sent = 0, request_len = strlen(request);
    while (sent < request_len) {
        ssize_t wrote = send(fd, request + sent, request_len - sent, 0);
        if (wrote <= 0) {
            close(fd);
            snprintf(error, error_size, "governor request failed: %s",
                     strerror(errno));
            return 0;
        }
        sent += (size_t)wrote;
    }
    size_t used = 0;
    for (;;) {
        if (used + 1 >= body_size) break;
        ssize_t got = recv(fd, body + used, body_size - used - 1, 0);
        if (got <= 0) break;
        used += (size_t)got;
        body[used] = '\0';
    }
    close(fd);
    body[used] = '\0';
    const char *json = strchr(body, '{');
    if (!json || used < 16) {
        snprintf(error, error_size, "governor returned no JSON body");
        return 0;
    }
    if (used > 2) memmove(body, json, strlen(json) + 1);
    return 1;
}

void h3_mem_plan_init(h3_mem_plan *plan) {
    memset(plan, 0, sizeof(*plan));
}

int h3_mem_plan_governor(h3_mem_plan *plan, char *error, size_t error_size) {
    plan->governor_reachable = 0;
    plan->governor_headroom_gib = 0.0;
    if (getenv("H3_RGOV_OFF")) {
        snprintf(plan->note, sizeof(plan->note),
                 "governor poll skipped (H3_RGOV_OFF); flag budget only");
        return 0;
    }
    const char *url = getenv("H3_RGOV_URL");
    if (!url || !*url) url = RGOV_DEFAULT_URL;
    char token[128];
    int have_token = load_governor_token(token, sizeof(token));
    char body[8192];
    if (!http_get(url, have_token ? token : NULL, body, sizeof(body),
                  error, error_size))
        return 0;
    int found = 0;
    double phys = scan_number(body, "phys_gb", &found);
    if (!found || phys <= 0.0) {
        snprintf(error, error_size, "governor body lacks phys_gb");
        return 0;
    }
    plan->governor_phys_gib = phys;
    plan->governor_free_gib = scan_number(body, "free_gb", NULL);
    plan->governor_inactive_gib = scan_number(body, "inactive_gb", NULL);
    plan->governor_wired_gib = scan_number(body, "wired_gb", NULL);
    plan->governor_compressed_gib = scan_number(body, "compressed_gb", NULL);
    plan->governor_swap_gib = scan_number(body, "swap_used_gb", NULL);
    /* Read-only headroom mirror of the governor's heavy-admit floor:
     * reclaimable memory above the 10 % availability floor, further capped
     * by the swap space left under the 25 GiB hard line. */
    double reclaimable = plan->governor_free_gib + plan->governor_inactive_gib
                       + 0.5 * plan->governor_compressed_gib;
    double avail_headroom = reclaimable - RGOV_HEAVY_AVAIL_FLOOR * phys;
    double swap_headroom = RGOV_HEAVY_SWAP_LIMIT_GIB - plan->governor_swap_gib;
    double headroom = avail_headroom < swap_headroom ? avail_headroom
                                                     : swap_headroom;
    if (headroom < 0.0) headroom = 0.0;
    plan->governor_headroom_gib = headroom;
    plan->governor_reachable = 1;
    return 1;
}

void h3_mem_plan_compute(h3_mem_plan *plan, int budget_gib,
                         unsigned active_blocks, unsigned total_blocks,
                         size_t block_weight_bytes, unsigned ring_slots) {
    plan->budget_gib = budget_gib;
    plan->active_blocks = active_blocks;
    plan->total_blocks = total_blocks;
    plan->block_weight_bytes = block_weight_bytes;
    plan->block_gib = (double)block_weight_bytes / GIB;
    plan->ring_gib = plan->block_gib * (double)ring_slots;
    const char *overhead = getenv("H3_PLAN_OVERHEAD_GIB");
    plan->overhead_gib = overhead ? strtod(overhead, NULL) : 4.0;
    double effective = (double)budget_gib;
    if (plan->governor_reachable &&
        plan->governor_headroom_gib < effective) {
        effective = plan->governor_headroom_gib;
        snprintf(plan->note, sizeof(plan->note),
                 "governor headroom %.2f GiB caps the %d GiB flag budget",
                 plan->governor_headroom_gib, budget_gib);
    } else if (plan->governor_reachable) {
        snprintf(plan->note, sizeof(plan->note),
                 "governor headroom %.2f GiB covers the %d GiB flag budget",
                 plan->governor_headroom_gib, budget_gib);
    }
    double usable = effective - plan->ring_gib - plan->overhead_gib;
    if (usable < 0.0) usable = 0.0;
    unsigned resident = plan->block_gib > 0.0
        ? (unsigned)(usable / plan->block_gib) : 0;
    if (resident > active_blocks) resident = active_blocks;
    plan->resident_blocks = resident;
    plan->stream_blocks = active_blocks - resident;
    plan->resident_gib = plan->block_gib * (double)resident;
    plan->headroom_left_gib = usable - plan->resident_gib;
}

void h3_mem_plan_print(const h3_mem_plan *plan) {
    printf("h3 memory plan (budget %d GiB%s)\n", plan->budget_gib,
           plan->governor_reachable ? "" : ", governor offline");
    printf("  block weight      %.2f GiB x %u active blocks (%u total)\n",
           plan->block_gib, plan->active_blocks, plan->total_blocks);
    if (plan->governor_reachable)
        printf("  governor        free %.2f + inactive %.2f + 0.5x compressed "
               "%.2f GiB, wired %.2f, swap %.2f -> headroom %.2f GiB\n",
               plan->governor_free_gib, plan->governor_inactive_gib,
               plan->governor_compressed_gib, plan->governor_wired_gib,
               plan->governor_swap_gib, plan->governor_headroom_gib);
    printf("  ring slots        %u streamed blocks resident at once "
           "(%.2f GiB GPU staging)\n", 4u, plan->ring_gib);
    printf("  host overhead     %.2f GiB reserved for activations/decoders\n",
           plan->overhead_gib);
    printf("  resident blocks   %u of %u active  (%.2f GiB GPU)\n",
           plan->resident_blocks, plan->active_blocks, plan->resident_gib);
    printf("  streamed blocks   %u of %u active\n", plan->stream_blocks,
           plan->active_blocks);
    printf("  headroom left     %.2f GiB\n", plan->headroom_left_gib);
    if (plan->note[0]) printf("  note              %s\n", plan->note);
}
