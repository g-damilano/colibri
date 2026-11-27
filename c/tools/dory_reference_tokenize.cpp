// Test-only NVIDIA vocabulary oracle; never linked into the native engine.
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    auto *vocab = llama_model_get_vocab(model);
    for (int i = 2; i < argc; i++) {
        std::ifstream input(argv[i], std::ios::binary);
        if (!input) return 1;
        std::string text((std::istreambuf_iterator<char>(input)), {});
        std::vector<llama_token> ids(text.size() + 64);
        int n = llama_tokenize(vocab, text.data(), (int)text.size(), ids.data(),
                               (int)ids.size(), false, true);
        if (n < 0) return 1;
        for (int t = 0; t < n; t++) std::printf("%s%d", t ? " " : "", ids[t]);
        std::puts("");
    }
    llama_model_free(model);
    return 0;
}
