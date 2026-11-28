#ifndef DORY_SERVE_H
#define DORY_SERVE_H

#include "tok.h"
#include "qwen36_sample.h" /* shared temperature/nucleus sampling, not a model alias */
#include "serve_codec.h"
#include "serve_poll.h"
#include <time.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif

static double dory_wall_seconds(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static double dory_rss_gb(void) {
    struct rusage r = {0};
    if (getrusage(RUSAGE_SELF, &r)) return 0;
#ifdef __APPLE__
    return r.ru_maxrss / 1e9;
#else
    return r.ru_maxrss * 1024.0 / 1e9;
#endif
}

static int dory_env_int(const char *key, int fallback, int min, int max) {
    const char *text = getenv(key);
    int value = fallback;
    if (text && dory_arg_int(text, min, max, &value)) return -1;
    return value;
}

/* A single admitted request; check control frames between native token steps. */
static int dory_control(const ColiServeWireProfile *wire, const char *id, int *eof) {
    if (!coli_serve_stdin_ready()) return 0;
    ColiServeCommand ctl = {0};
    int read = coli_serve_read_command(stdin, wire, &ctl);
    if (read == COLI_SERVE_READ_EOF) { *eof = 1; return 1; }
    if (read < 0) { *eof = 1; coli_serve_command_dispose(&ctl); return 1; }
    int cancel = (ctl.kind == COLI_SERVE_COMMAND_CANCEL || ctl.kind == COLI_SERVE_COMMAND_STOP)
                 && !strcmp(ctl.id, id);
    if (ctl.kind == COLI_SERVE_COMMAND_SUBMIT)
        coli_serve_write_error(stdout, ctl.id, "Dory supports one admitted request");
    coli_serve_command_dispose(&ctl);
    return cancel;
}

static int dory_serve(const char *dir, const char *context_text) {
    int rc = 1, eof = 0;
    DoryModel *m = calloc(1, sizeof *m);
    DoryState state = {0};
    Tok tok = {0};
    jval *config = NULL;
    char path[4096], *text = NULL;
    if (!m) return 1;
    coli_serve_stdio_init();
    int loops = dory_env_int("DORY_LOOPS", 0, 1, 4);
    int threads = dory_env_int("THREADS", 8, 1, 256);
    int context = 2048;
    if (context_text && dory_arg_int(context_text, 1, 1048576, &context)) context = -1;
    int slots = dory_env_int("KV_SLOTS", 1, 1, 1);
    int prefix_reuse=dory_env_int("DORY_PREFIX_REUSE",0,0,1);
    if (loops < 0 || threads < 0 || context < 0 || slots < 0 || prefix_reuse < 0) {
        dory_fail(m, "invalid DORY_LOOPS/THREADS/CTX/KV_SLOTS/DORY_PREFIX_REUSE"); goto done;
    }
    if (snprintf(path, sizeof path, "%s/config.json", dir) >= (int)sizeof path) goto done;
    text = tk_read_file(path, NULL);
    config = json_parse_checked(text);
    jval *kind = config ? json_get(config, "model_type") : NULL;
    jval *link = config ? json_get(config, "colibri_gguf") : NULL;
    jval *source = link ? json_get(link, "source") : NULL;
    jval *mode = link ? json_get(link, "mode") : NULL;
    if (!kind || kind->t != J_STR || strcmp(kind->str, "dory") ||
        !source || source->t != J_STR || !mode || mode->t != J_STR || strcmp(mode->str, "link")) {
        dory_fail(m, "Dory requires a validated GGUF link import"); goto done;
    }
    if (dory_model_load(m, source->str, loops, getenv("DORY_KV_CACHE"))) goto done;
    if (getenv("COLI_CUDA") && strcmp(getenv("COLI_CUDA"), "0") && dory_cuda_enable(m, 0)) goto done;
    if (dory_state_init(&state, m, context, threads)) goto done;
    if (snprintf(path, sizeof path, "%s/tokenizer.json", dir) >= (int)sizeof path) goto done;
    tok_load(&tok, path);
    if (tok.n_ids != m->vocab) { dory_fail(m, "tokenizer vocabulary mismatch"); goto done; }
    int eos = (int)gguf_get_int(&m->gg, "tokenizer.ggml.eos_token_id", -1);
    int end = tok_id_of(&tok, "<|im_end|>");
    ColiServeWireProfile wire = {
        .max_header_bytes = 4096, .max_payload_bytes = 4 * 1024 * 1024,
        .max_tokens = context, .require_exact_lf = 1, .require_finite_sampling = 1,
    };
    fprintf(stderr, "[Dory] loops=%d cache=%s ctx=%d backend=%s; token-at-a-time prefill\n",
            m->loops, m->last_loop ? "last_loop" : "per_loop", context,
            m->cuda_enabled ? "CUDA matrices" : "CPU");
    if (!coli_serve_write_ready_caps(stdout, dory_rss_gb(), "chat=1 vision=0")) goto done;
    while (!eof) {
        ColiServeCommand cmd = {0};
        int read = coli_serve_read_command(stdin, &wire, &cmd);
        if (read == COLI_SERVE_READ_EOF) break;
        if (read < 0) {
            coli_serve_write_error(stdout, cmd.id, "invalid Dory protocol frame");
            coli_serve_command_dispose(&cmd);
            break; /* malformed frames cannot be resynchronized safely */
        }
        if (cmd.kind != COLI_SERVE_COMMAND_SUBMIT) {
            coli_serve_command_dispose(&cmd); continue;
        }
        if (cmd.slot || cmd.logprobs || cmd.pin || cmd.extension_bytes ||
            cmd.temperature < 0 || cmd.top_p <= 0 || cmd.top_p > 1 ||
            memchr(cmd.payload, 0, (size_t)cmd.payload_bytes)) {
            coli_serve_write_error(stdout, cmd.id, "unsupported Dory request option");
            coli_serve_command_dispose(&cmd); continue;
        }
        int cap = (int)cmd.payload_bytes + 64;
        int *ids = malloc((size_t)cap * sizeof(int));
        if (!ids) { coli_serve_command_dispose(&cmd); goto done; }
        int n = tok_encode(&tok, (const char *)cmd.payload, (int)cmd.payload_bytes, ids, cap);
        if (!n || n >= context) {
            coli_serve_write_error(stdout, cmd.id, "prompt empty or exceeds Dory context");
            free(ids); coli_serve_command_dispose(&cmd); continue;
        }
        int reused=0;
        if(prefix_reuse)reused=dory_prefix_prepare(&state,ids,n);
        else dory_state_reset(&state);
        if(reused<0) {
            coli_serve_write_error(stdout,cmd.id,m->err);
            free(ids);coli_serve_command_dispose(&cmd);continue;
        }
        m->err[0] = 0;
        int stopped = 0, failed = 0, count = 0, limited = 0;
        if (!coli_serve_write_accept(stdout, cmd.id, n)) { free(ids); coli_serve_command_dispose(&cmd); goto done; }
        for (int i = reused; i < n;) {
            if (dory_control(&wire, cmd.id, &eof)) { stopped = 1; break; }
            int rows=dory_prefill_chunk_size(&state,n-i);
            if (dory_prefill_logits(&state,ids+i,rows,i+rows==n)) { failed = 1; break; }
            i+=rows;
        }
        if(prefix_reuse && !stopped && !failed && reused!=n && dory_prefix_save(&state,ids,n))
            failed=1;
        if(prefix_reuse)
            fprintf(stderr,"[Dory prefix] prompt=%d reused=%d snapshot_bytes=%zu device_bytes=%zu\n",n,reused,
                    state.prefix?state.prefix->snapshot_bytes:0,dory_prefix_device_bytes(&state));
        free(ids);
        double decode_start = dory_wall_seconds();
        while (!failed && !stopped && count < cmd.max_tokens) {
            if (dory_control(&wire, cmd.id, &eof)) { stopped = 1; break; }
            int token = serve_sample(state.logits, m->vocab, cmd.temperature, cmd.top_p);
            count++;
            if (token == eos || token == end) { stopped = 1; break; }
            const char *piece = tok.id2str[token];
            size_t max = piece ? strlen(piece) + 1 : 1;
            char *bytes = malloc(max);
            if (!bytes) { failed = 1; dory_fail(m, "OOM decoding token"); break; }
            int len = tok_decode(&tok, &token, 1, bytes, (int)max);
            int wrote = coli_serve_write_data(stdout, cmd.id, bytes, (size_t)len);
            free(bytes);
            if (!wrote) { eof = 1; stopped = 1; break; }
            if (count >= cmd.max_tokens || state.position >= context) { limited = 1; break; }
            if (dory_forward(&state, token)) { failed = 1; break; }
        }
        if (failed) {dory_prefix_invalidate(&state);coli_serve_write_error(stdout, cmd.id, m->err);}
        else {
            double elapsed = dory_wall_seconds() - decode_start;
            ColiServeDone stats = {.completion_tokens = count, .prompt_tokens = n,
                                  .length_limited = limited, .rss_gb = dory_rss_gb(),
                                  .tokens_per_second = elapsed > 0 ? count / elapsed : 0};
            coli_serve_write_done(stdout, cmd.id, &stats);
        }
        coli_serve_command_dispose(&cmd);
    }
    rc = 0;
done:
    if (rc) fprintf(stderr, "LOAD_FAIL kind=invalid_model Dory: %s\n", m->err);
    tok_free(&tok);
    if (config) json_free(config);
    free(text);
    dory_state_free(&state); dory_model_free(m); free(m);
    return rc;
}
#endif
