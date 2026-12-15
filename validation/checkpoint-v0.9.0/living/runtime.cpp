// Test fixture only, pinned Qwen2.5 0.5B, CPU, single contiguous KV sequence.
#include <llama.h>
#include <algorithm>
#define CHECK(x) do { if (!(x)) std::abort(); } while(0)
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
static llama_context *ctx;
static llama_model *model;
static int layer;
static constexpr int tokens=1024, layers=24, row=256, block=tokens*row;
static std::vector<uint8_t> blank;
static std::vector<float> reference;
static llama_token next;
typedef bool (*source)(void *, int, uint8_t *, uint8_t *, size_t);
static source pull;
static void *state;
static bool observe(ggml_tensor *t, bool ask, void *) {
    if (t->op!=GGML_OP_FLASH_ATTN_EXT || !pull) return false;
    if (!ask) return true;
    auto cache=[&](int i){
        auto p=t->src[i];
        while (p->view_src) p=p->view_src;
        CHECK(ggml_backend_buffer_is_host(p->buffer));
        CHECK(p->type==GGML_TYPE_F16 && ggml_nbytes(p)>=block);
        CHECK(std::string(p->name)==std::string(i==1?"cache_k_l":"cache_v_l")+std::to_string(layer));
        return static_cast<uint8_t*>(p->data);
    };
    CHECK(layer<layers);
    auto k=cache(1),v=cache(2);
    if(!pull(state,layer,k,v,block)) std::abort();
    ++layer;
    return true;
}
static std::vector<float> step(){
    auto token=next;
    CHECK(!llama_decode(ctx,llama_batch_get_one(&token,1)));
    auto logits=llama_get_logits_ith(ctx,-1);
    return {logits,logits+llama_vocab_n_tokens(llama_model_get_vocab(model))};
}
extern "C" void setup(const char *file, uint8_t *raw){
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;
    model=llama_model_load_from_file(file,mp); CHECK(model && llama_model_n_layer(model)==layers);
    auto p=llama_context_default_params();
    p.n_ctx=2048;p.n_batch=tokens;p.n_threads=p.n_threads_batch=4;
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;p.offload_kqv=false;p.cb_eval=observe;
    ctx=llama_init_from_model(model,p);CHECK(ctx);
    std::ifstream f("target/data/prompt");
    std::string prompt((std::istreambuf_iterator<char>(f)),{});
    std::vector<llama_token> input(prompt.size()+16);
    CHECK(llama_tokenize(llama_model_get_vocab(model),prompt.data(),prompt.size(),input.data(),input.size(),true,false)>tokens);
    CHECK(!llama_decode(ctx,llama_batch_get_one(input.data(),tokens)));
    blank.resize(llama_state_seq_get_size(ctx,0));
    CHECK(llama_state_seq_get_data(ctx,blank.data(),blank.size(),0)==blank.size());
    auto first=llama_get_logits_ith(ctx,-1); next=std::max_element(first,first+llama_vocab_n_tokens(llama_model_get_vocab(model)))-first;
    size_t offset=16+12*tokens;
    CHECK(blank.size()==offset+2*layers*(12+block));
    for(int i=0;i<2*layers;++i){
        uint64_t stride; int type;
        memcpy(&type,&blank[offset],4);memcpy(&stride,&blank[offset+4],8);
        CHECK(type==GGML_TYPE_F16 && stride==row);
        offset+=12;
        memcpy(raw+block*(2*(i%layers)+i/layers),&blank[offset],block);
        memset(&blank[offset],0,block);offset+=block;
    }
    reference=step();
}
extern "C" int resume_step(source cb,void *user){
    llama_memory_clear(llama_get_memory(ctx),true);
    CHECK(llama_state_seq_set_data(ctx,blank.data(),blank.size(),0)==blank.size());
    state=user;pull=cb;layer=0;
    auto output=step();pull=nullptr;state=nullptr;
    CHECK(layer==layers);
    CHECK(!memcmp(output.data(),reference.data(),output.size()*sizeof(float)));
    return std::max_element(output.begin(),output.end())-output.begin();
}
extern "C" void finish(){llama_free(ctx);llama_model_free(model);llama_backend_free();}
