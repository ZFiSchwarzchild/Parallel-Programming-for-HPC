#include <iostream>
#include <limits>       // std::numeric_limits
#include <cstdint>
#include <vector>
#include <iomanip>      // std::fixed  std::setprecison
#include <omp.h>

#include "../../include/hpc_helpers.hpp"
#include "../../include/binary_IO.hpp"

#define MODE dynamic

template<typename value_t,
         typename index_t>
    // all_vs_all：计算每个测试样本与每个训练样本之间的 L2 距离平方，存入 delta。
void all_vs_all(value_t* test,
                value_t* train,
                value_t* delta,
                index_t num_test,
                index_t num_train,
                index_t num_features,
                bool parallel){
    #pragma omp parallel for schedule(MODE) num_threads(16) if(parallel)  // collapse(2) 
    for(index_t i = 0; i < num_test; i++){
        for(index_t j = 0; j < num_train; j++){
            value_t accum = value_t(0);
            // for-grained parallelism
            // #pragma omp parallel for reduction(+:accum) if(parallel)
            for(index_t k = 0; k < num_features; k++){
                const value_t residue = test[i*num_features + k] - train[j*num_features + k];
                accum += residue*residue; 
            }
            delta[i*num_train + j] = accum;
        }
    }
}

// 并行标签预测
template    <typename label_t,
             typename value_t,
             typename index_t>
// accuracy：对每个测试样本找距离最小的训练样本，用 one-hot 标签比较预测类别与真实类别，计算准确率。
value_t accuracy(label_t* label_test,
                 label_t* label_train,
                 value_t* delta,
                 index_t num_test,
                 index_t num_train,
                 index_t num_classes,
                 bool parallel){
    index_t counter = index_t(0);       //正确分类计数，初始为 0。

    #pragma omp parallel for reduction(+:counter) num_threads(16) if(parallel)
    for(index_t i = 0; i < num_test; i++){
        // the initial distance is float::max
        // the initial index j_start is some dummy value
        value_t bsf = std::numeric_limits<value_t>::max();      // 当前最小距离，初始为 float 最大值
        index_t jst = std::numeric_limits<index_t>::max();      // ``j_start``：当前最小距离对应的训练样本索引，初始为最大值。站位。

        // find training sample with smallest distance
        // 遍历所有训练样本，读取测试样本 i 到训练样本 j 的距离，找到最小值，记录最近邻索引 jst。
        for(index_t j = 0; j < num_train; j++){
            const value_t value = delta[i*num_train+j];
            if(value < bsf){
                bsf = value;
                jst = j;
            }
        }

        // compare predicted label with original label
        // #pragma omp parallel for reduction(&& : match) if(parallel)
        // 比较 one-hot 标签。
        // 对每个类别 k，如果测试样本的 one-hot 标签和最近邻训练样本的 one-hot 标签对应位都相等，则 match 保持 true。
        // &= 不会短路，但正确。
        bool match = true;
        for(index_t k = 0; k < num_classes; k++){
            match &= label_test[i*num_classes+k] == label_train[jst*num_classes+k];            
        }   
        counter += match;     // counter += match 把 bool 转成 0/1 累加。
    }
    return value_t(counter)/value_t(num_test);
}



int main(int argc, char* argv[]){

    // run parallelized when any command line argument given
    const bool parallel = argc > 1;

    std::cout << "running "
                << (parallel ? "in parallel" : "sequential")
                << std::endl;

    // the shape of the data matrices
    const uint64_t num_features = 28*28;
    const uint64_t num_classes = 10;
    const uint64_t num_entries = 65000;
    const uint64_t num_train = 55000;
    const uint64_t num_test = num_entries - num_train;

    // memory for the data matrices and all-pair matrix
    std::vector<float> input(num_entries*num_features);
    std::vector<float> label(num_entries*num_classes);
    std::vector<float> delta(num_test*num_train);

    // get the images and labels from disk
    load_binary(input.data(),input.size(),"./data/X.bin");
    load_binary(label.data(),label.size(),"./data/Y.bin");

    TIMERSTART(all_vs_all)
    const uint64_t inp_off = num_train * num_features;
    all_vs_all(input.data()+inp_off,
                input.data(),
                delta.data(),
                num_test,
                num_train,
                num_features,
                parallel);
    TIMERSTOP(all_vs_all)

    TIMERSTART(classify)
    const uint64_t lbl_off = num_train * num_classes;
    auto acc = accuracy(label.data() + lbl_off,
                        label.data(),
                        delta.data(),
                        num_test,
                        num_train,
                        num_classes,
                        parallel);
    TIMERSTOP(classify)

    std::cout << "test accuracy: " << std::fixed << std::setprecision(4)
                << acc << std::endl;
    return 0;
}