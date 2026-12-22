#include <iostream>
#include <vector>

#include "../../include/hpc_helpers.hpp"
#include "../../include/binary_IO.hpp"

#define MODE dynamic

template <typename value_t,
          typename index_t>
void inner_product(value_t* data,
                    value_t* delta,
                    index_t num_entries,
                    index_t num_featrues,
                    bool parallel) {
    #pragma omp parallel for schedule(MODE) if(parallel)
    for(index_t i = 0; i < num_entries; i++){
        for(index_t j = 0; j < num_entries; j++){
            value_t accum = value_t(0);
            for(index_t k = 0; k < num_featrues; k++){
                accum += data[i*num_featrues+k] * data[j*num_featrues+k];                
            }
            delta[i*num_entries+j] = accum;
            delta[j*num_entries+i] = accum;
        }
    }
}

template <typename value_t,
          typename index_t>
void inner_product_uptri(value_t* data,
                    value_t* delta,
                    index_t num_entries,
                    index_t num_featrues,
                    bool parallel) {
    #pragma omp parallel for schedule(dynamic) if(parallel)
    for(index_t i = 0; i < num_entries; i++){
        // 对角线： dot(x_i,x_i)
        value_t diag = value_t(0);
        for(index_t k = 0; k < num_featrues;k++){
            diag += data[i*num_featrues+k] * data[i*num_featrues+k];
        }
        delta[i*num_entries+i] = diag;

        // 只算上三角，写一次+镜像写
        for(index_t j = i+1; j < num_entries; j++){
            value_t accum = value_t(0);
            for(index_t k = 0; k < num_featrues; k++){
                accum += data[i*num_featrues+k] * data[j*num_featrues+k];                
            }
            delta[i*num_entries+j] = accum;
            delta[j*num_entries+i] = accum;
        }
    }
}


int main(int argc, char* argv[]){

    // run parallelized when any command line argument given
    const bool parallel = argc > 1;

    std::cout << "running "
                << (parallel ? "in parallel" : "sequentially")
                << std::endl;

    const uint64_t num_features = 28*28;
    const uint64_t num_entries = 65000;

    TIMERSTART(alloc)
    std::vector<float> input(num_entries*num_features);
    std::vector<float> delta(num_entries*num_entries);
    TIMERSTOP(alloc)

    TIMERSTART(read_data)
    load_binary(input.data(),input.size(),"./data/X.bin");
    TIMERSTOP(read_data)

    TIMERSTART(inner_product_uptri)
    inner_product_uptri(input.data(),delta.data(),
                    num_entries,num_features,parallel);
    TIMERSTOP(inner_product_uptri)

    // TIMERSTART(inner_product)
    // inner_product(input.data(),delta.data(),
    //                 num_entries,num_features,parallel);
    // TIMERSTOP(inner_product)

    return 0;
}