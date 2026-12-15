// Controlled local fixture. Build with llama.cpp b8640 and matching ggml.
#include <algorithm>
#include <llama.h>
#include <fstream>
#include <iterator>
#include <vector>
#include <stdexcept>
#include <string>
void check(bool ok) { if (!ok) throw std::runtime_error("capture failed"); }
int main(int argc,char** argv){
    check(argc==3);
    ggml_backend_load_all(); llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    auto m=llama_model_load_from_file(argv[1],mp);
    check(m);
    std::ifstream in(argv[2]);
    std::string text((std::istreambuf_iterator<char>(in)),{});
    std::vector<llama_token> tokens(text.size()+16);
    check(llama_tokenize(llama_model_get_vocab(m),text.data(),text.size(),tokens.data(),tokens.size(),true,false)>11264);
    for(std::string dtype: {"f16","bf16"}){
        auto params=llama_context_default_params();
        params.n_ctx=params.n_batch=512;
        params.type_k=params.type_v=dtype=="f16"?GGML_TYPE_F16:GGML_TYPE_BF16;
        params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        for(int i=0;i<22;++i){
            auto ctx=llama_init_from_model(m,params);
            check(ctx);
            std::vector<llama_token> prompt(tokens.begin(),tokens.begin()+512);
            if(i>=6 && i<=10)std::copy_n(tokens.begin()+i*512,512,prompt.begin());else if(i>1)std::copy_n(tokens.begin()+i*512+384,128,prompt.begin()+384);
            check(llama_decode(ctx,llama_batch_get_one(prompt.data(),512))==0);
            auto path=dtype+std::to_string(i)+".seq";
            check(llama_state_seq_save_file(ctx,path.c_str(),0,prompt.data(),512)>0);
            llama_free(ctx);
        }
    }
    llama_model_free(m);
    llama_backend_free();
}
