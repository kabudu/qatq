// Deterministic single-sequence replay against the pinned llama.cpp library.
// Use only native sequence files produced by this runner and verified by QATQ.
#include "llama.h"
#include <algorithm>

#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int context_size = 2048;
constexpr int batch_size = 32;
constexpr int continuation = 16;

void decode(llama_context *ctx, llama_token *tokens, int count) {
    if (llama_decode(ctx, llama_batch_get_one(tokens, count)) != 0) {
        throw std::runtime_error("llama_decode failed");
    }
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 6 || argc > 7) {
            throw std::runtime_error(
                "usage: checkpoint-replay <save|load|load-offset> <model.gguf> <f16|bf16> <prompt.txt> <state> [re-exported.state]");
        }
        const std::string action = argv[1];
        const std::string dtype = argv[3];
        const bool occupied = action == "load-offset";
        if ((action != "save" && action != "load" && !occupied)
            || (dtype != "f16" && dtype != "bf16") || (occupied != (argc == 7))) {
            throw std::runtime_error("invalid action or cache dtype");
        }

        std::ifstream prompt_file(argv[4], std::ios::binary);
        if (!prompt_file) {
            throw std::runtime_error("unable to open prompt");
        }
        const std::string prompt((std::istreambuf_iterator<char>(prompt_file)), {});
        if (prompt.empty() || prompt.size() > 1024 * 1024) {
            throw std::runtime_error("prompt outside supported size");
        }

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[2], mp), llama_model_free);
        if (!model) {
            throw std::runtime_error("model load failed");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = context_size;
        cp.n_batch = batch_size;
        cp.n_ubatch = batch_size;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.n_seq_max = occupied ? 2 : 1;
        if (occupied) {
            cp.kv_unified = true;
        }
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = dtype == "f16" ? GGML_TYPE_F16 : GGML_TYPE_BF16;
        const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) {
            throw std::runtime_error("context allocation failed");
        }
        const auto *vocab = llama_model_get_vocab(model.get());
        std::vector<llama_token> tokens(context_size);
        const int count = llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()),
                                         tokens.data(), context_size, true, false);
        if (count < 2 || count + continuation > context_size) {
            throw std::runtime_error("prompt token count outside supported context");
        }
        const auto prefix = static_cast<size_t>(count - 1);
        if (action == "save") {
            for (int start = 0; start < count - 1; start += batch_size) {
                decode(ctx.get(), tokens.data() + start, std::min(batch_size, count - 1 - start));
            }
            if (llama_state_seq_save_file(ctx.get(), argv[5], 0, tokens.data(), prefix) == 0) {
                throw std::runtime_error("sequence state save failed");
            }
        } else {
            if (occupied) {
                // Keep a different sequence in the first physical cache slot.
                llama_batch filler = llama_batch_init(1, 0, 1);
                filler.n_tokens = 1;
                filler.token[0] = tokens[0];
                filler.pos[0] = 0;
                filler.n_seq_id[0] = 1;
                filler.seq_id[0][0] = 1;
                filler.logits[0] = false;
                const int status = llama_decode(ctx.get(), filler);
                llama_batch_free(filler);
                if (status != 0) {
                    throw std::runtime_error("unable to occupy destination cache slot");
                }
            }
            std::vector<llama_token> loaded(context_size);
            size_t loaded_count = 0;
            if (llama_state_seq_load_file(ctx.get(), argv[5], 0, loaded.data(), loaded.size(), &loaded_count) == 0
                || loaded_count != prefix || !std::equal(loaded.begin(), loaded.begin() + prefix, tokens.begin())) {
                throw std::runtime_error("sequence state did not restore the expected prompt prefix");
            }
            if (occupied && (
                llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 1) != 0
                || llama_state_seq_save_file(ctx.get(), argv[6], 0, tokens.data(), prefix) == 0)) {
                throw std::runtime_error("unable to verify occupied destination and re-export restored sequence");
            }
        }

        auto current = tokens[count - 1];
        const std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            llama_sampler_init_greedy(), llama_sampler_free);
        for (int step = 0; step < continuation; ++step) {
            decode(ctx.get(), &current, 1);
            current = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            std::cout << current << '\n' << std::flush;
        }
        return 0;
    } catch (const std::exception &err) {
        std::cerr << "checkpoint replay: " << err.what() << '\n';
        return 1;
    }
}
