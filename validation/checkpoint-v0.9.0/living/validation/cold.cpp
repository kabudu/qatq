// macOS-only test fixture. Abort on mismatch, never use as a runtime loader.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <libproc.h>
#include <llama.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      std::abort();                                                            \
  } while (0)
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static llama_context *ctx;
static llama_model *model;
static size_t layer;
static size_t tokens, layers, row, block;
static std::vector<uint8_t> blank;
static std::vector<float> reference;
static llama_token next;
typedef bool (*source)(void *, int, uint8_t *, uint8_t *, size_t);
static source pull;
static void *state;
static bool observe(ggml_tensor *t, bool ask, void *) {
  if (t->op != GGML_OP_FLASH_ATTN_EXT || !pull)
    return false;
  if (!ask)
    return true;
  auto cache = [&](int i) {
    auto p = t->src[i];
    while (p->view_src)
      p = p->view_src;
    CHECK(ggml_backend_buffer_is_host(p->buffer));
    CHECK(p->type == GGML_TYPE_F16 && p->nb[1] == row &&
          ggml_is_contiguous(p) && ggml_nbytes(p) >= block + row);
    CHECK(std::string(p->name) ==
          std::string(i == 1 ? "cache_k_l" : "cache_v_l") +
              std::to_string(layer));
    return static_cast<uint8_t *>(p->data);
  };
  CHECK(layer < layers);
  auto k = cache(1), v = cache(2);
  if (!pull(state, layer, k, v, block))
    std::abort();
  ++layer;
  return true;
}
static std::vector<float> step() {
  auto token = next;
  CHECK(!llama_decode(ctx, llama_batch_get_one(&token, 1)));
  auto logits = llama_get_logits_ith(ctx, -1);
  return {logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model))};
}
extern "C" void setup(const char *file, uint8_t *raw, size_t capacity, size_t n,
                      size_t l, size_t stride) {
  tokens = n;
  layers = l;
  row = stride;
  block = tokens * row;
  CHECK(layers * 2 * block == capacity && capacity <= 67108864);
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  model = llama_model_load_from_file(file, mp);
  CHECK(model && llama_model_n_layer(model) == int(layers));
  auto p = llama_context_default_params();
  p.n_ctx = 2048;
  p.n_batch = tokens;
  p.n_threads = p.n_threads_batch = 4;
  p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  p.offload_kqv = false;
  p.cb_eval = observe;
  ctx = llama_init_from_model(model, p);
  CHECK(ctx);
  std::ifstream f("target/data/prompt", std::ios::ate);
  CHECK(f && f.tellg() > 0 && f.tellg() < 1048576);
  f.seekg(0);
  std::string prompt((std::istreambuf_iterator<char>(f)), {});
  std::vector<llama_token> input(prompt.size() + 16);
  const int32_t count =
      llama_tokenize(llama_model_get_vocab(model), prompt.data(), prompt.size(),
                     input.data(), input.size(), true, false);
  CHECK(count > 0 && static_cast<size_t>(count) > tokens);
  fprintf(stderr, "tokenized %d tokens\n", count);
  CHECK(!llama_decode(ctx, llama_batch_get_one(input.data(), tokens)));
  blank.resize(llama_state_seq_get_size(ctx, 0));
  CHECK(llama_state_seq_get_data(ctx, blank.data(), blank.size(), 0) ==
        blank.size());
  auto first = llama_get_logits_ith(ctx, -1);
  next = std::max_element(first, first + llama_vocab_n_tokens(
                                             llama_model_get_vocab(model))) -
         first;
  auto word = [](size_t i) {
    uint32_t v;
    CHECK(i + 4 <= blank.size());
    memcpy(&v, &blank[i], 4);
    return v;
  };
  CHECK(word(0) == 1 && word(4) == tokens && word(8 + 12 * tokens) == 0 &&
        word(12 + 12 * tokens) == layers);
  for (size_t i = 0; i < tokens; i++)
    CHECK(word(8 + 12 * i) == i && word(12 + 12 * i) == 1 &&
          word(16 + 12 * i) == 0);
  size_t offset = 16 + 12 * tokens;
  CHECK(blank.size() == offset + 2 * layers * (12 + block));
  for (size_t i = 0; i < 2 * layers; ++i) {
    uint64_t stride;
    int type;
    memcpy(&type, &blank[offset], 4);
    memcpy(&stride, &blank[offset + 4], 8);
    CHECK(type == GGML_TYPE_F16 && stride == row);
    offset += 12;
    memcpy(raw + block * (2 * (i % layers) + i / layers), &blank[offset],
           block);
    memset(&blank[offset], 0, block);
    offset += block;
  }
  reference = step();
  for (float v : reference)
    CHECK(std::isfinite(v));
}
extern "C" void reset() {
  llama_memory_clear(llama_get_memory(ctx), true);
  CHECK(llama_state_seq_set_data(ctx, blank.data(), blank.size(), 0) ==
        blank.size());
}
extern "C" int resume_step(source cb, void *user) {
  state = user;
  pull = cb;
  layer = 0;
  auto output = step();
  pull = nullptr;
  state = nullptr;
  CHECK(layer == layers);
  CHECK(
      !memcmp(output.data(), reference.data(), output.size() * sizeof(float)));
  return std::max_element(output.begin(), output.end()) - output.begin();
}
extern "C" void finish() {
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
}

extern "C" uint64_t disk_bytes() {
  rusage_info_v4 r{};
  CHECK(proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&r) == 0);
  return r.ri_diskio_bytesread;
}
// Invalidate only these private, synchronized benchmark files, never the host
// cache.
extern "C" size_t pages(int fd, size_t n, int invalidate) {
  CHECK(getpagesize() == 16384);
  auto p = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
  CHECK(p != MAP_FAILED);
  if (invalidate)
    CHECK(msync(p, n, MS_INVALIDATE | MS_SYNC) == 0);
  std::vector<char> v((n + getpagesize() - 1) / getpagesize());
  CHECK(mincore(p, n, v.data()) == 0);
  CHECK(munmap(p, n) == 0);
  return std::count_if(v.begin(), v.end(),
                       [](char c) { return (c & MINCORE_INCORE) != 0; });
}
