#include <iostream>
#include <limits>       // numerical limits of data types
#include <vector>       // std::vector
#include <cmath>        // std::max

#include "../../include/hpc_helpers.hpp"
#include "../../include/binary_IO.hpp"

template<typename value_t,
         typename index_t>
void softmax_regression(
    value_t* input,
    value_t* output,
    value_t* weights,
    value_t* bias,
    index_t n_input,
    index_t n_output) {

    for(index_t j = 0; j < n_input; j++){
        value_t accum = value_t(0);
        for(index_t k = 0; k < n_input; k++){
            accum += weights[j*n_input+k]*input[k] ;            
        }
        output[j] = accum + bias[j];
    }

    value_t norm = value_t(0);
    value_t mu = std::numeric_limits<value_t>::lowest();

    // compute mu = max(z_j)
    for(index_t index = 0; index < n_output; index++){
        mu = std::max(mu,output[index]);
    }

    // compute y_j = exp(z_j-mu)
    for(index_t j = 0; j < n_output; j++){
        output[j] = std::exp(output[j]-mu);
    }

    // compute Z = sum_j z_j
    for(index_t j = 0; j < n_output; j++){
        norm += output[j];
    }

    // compute z_j/Z
    for(index_t j = 0; j < n_output; j++){
        output[j] /= norm;
    }

}

int main(){
    return 0;
}