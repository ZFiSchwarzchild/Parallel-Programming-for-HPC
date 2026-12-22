#include <iostream>
#include <limits>
#include <vector>
#include <cstdint>
#include <iomanip>
#include <omp.h>

#include "../../include/hpc_helpers.hpp"
#include "../../include/binary_IO.hpp"

// 优化1  ->  融合两阶段，不存 delta
// all_vs_all：写 delta（2.2 GB）
// accuracy：读 delta，找最近邻
// delta 完全可以不存。对每个测试样本 i，边算距离边维护最小值和最近邻下标即可。
// 把 all_vs_all 和 accuracy 融合成一个函数，不分配 delta，边算距离边找最近邻。
// 其余结构、OpenMP 开关、计时、数据加载都保持原样。

// #define MODE static
#define MODE dynamic

template <typename label_t,
          typename value_t,
          typename index_t>
value_t accuracy_fused (label_t* label_test,
                        label_t* label_train,
                        value_t* test,
                        value_t* train,
                        index_t num_test,
                        index_t num_train, 
                        index_t num_features,
                        index_t num_classes,
                        bool parallel){
    index_t counter = index_t(0);

    #pragma omp parallel for schedule(MODE) reduction(+ : counter) if(parallel)
    for(index_t i = 0; i < num_test; i++){
        value_t bsf = std::numeric_limits<value_t>::max();
        index_t jst = std::numeric_limits<index_t>::max();

        const value_t* x = test + i * num_features;

        // 遍历所有训练样本，计算距离并维护最小值
        for(index_t j = 0; j < num_train; j++){
            const value_t* y = train + j * num_features;
            value_t accum = value_t(0);

            for(index_t k = 0; k < num_features; k++){
                const value_t residue = x[k] - y[k];
                accum += residue * residue;
            }
            if(accum < bsf){
                bsf = accum;
                jst = j;
            }
        }

        // 比较 one - hot 标签
        bool match = true;
        for(index_t k = 0; k < num_classes; k++){
            match &= label_test[i*num_classes+k] == label_train[jst*num_classes+k];
        }
        counter += match;
    }
    return value_t(counter)/value_t(num_test);
}


int main(int argc, char* argv[]){
    const bool parallel = argc > 1;
    
    std::cout << "running "
                << (parallel ? "in parallel" : "sequential")
                << std::endl;

    const uint64_t num_features = 28*28;
    const uint64_t num_classes = 10;
    const uint64_t num_entries = 65000;
    const uint64_t num_train = 55000;
    const uint64_t num_test = num_entries - num_train;

    // memory for the data matrices
    std::vector<float> input(num_entries*num_features);
    std::vector<float> label(num_entries*num_classes);   

    load_binary(input.data(),input.size(),"./data/X.bin");      // input.data()   // 类型是 float*，指向 input[0] 即 &input[0]
    load_binary(label.data(),label.size(),"./data/Y.bin");

    TIMERSTART(classify)
    const uint64_t inp_off = num_train * num_features;
    const uint64_t lbl_off = num_train * num_classes;
    auto acc = accuracy_fused(
                        label.data()+lbl_off,
                        label.data(),
                        input.data() + inp_off,
                        input.data(),
                        num_test,
                        num_train,
                        num_features,
                        num_classes,
                        parallel);
    TIMERSTOP(classify)

    std::cout << "test accuracy: " << std::fixed << std::setprecision(4)
            << acc << std::endl;  
    return 0;  
}