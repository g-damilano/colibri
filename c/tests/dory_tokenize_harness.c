#include "../tok.h"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    Tok tok = {0};
    tok_load(&tok, argv[1]);
    for (int i = 2; i < argc; i++) {
        long len;
        char *text = tk_read_file(argv[i], &len);
        int cap = (int)len + 64;
        int *ids = malloc((size_t)cap * sizeof(int));
        if (!ids) return 1;
        int n = tok_encode(&tok, text, (int)len, ids, cap);
        for (int t = 0; t < n; t++) printf("%s%d", t ? " " : "", ids[t]);
        puts("");
        free(ids); free(text);
    }
    tok_free(&tok);
    return 0;
}
