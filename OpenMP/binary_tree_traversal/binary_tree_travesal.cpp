#include <iostream>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include "../../include/hpc_helpers.hpp"

#define VALUE_T double

template <typename value_t>
class Node{
    public:
    value_t value_;         // 节点值
    Node<value_t>* left_;   // 左子节点指针
    Node<value_t>* right_;  // 右子节点指针

    Node(){}
    Node(value_t value):value_(value) {}
    Node(value_t value,Node<value_t>* left,Node<value_t>* right)
    :value_(value),left_(left),right_(right){}

    // inorder tree traversal, calling func with each value
    // again, we are using the if clause of the omp pragma
    // to be able to corditionally enable OpenMP
    void traverse(auto func, bool parallel = false){
        if(this->left_){
            #pragma omp task if(parallel)
            this->left_->traverse(func, parallel);
        }
        func(this->value_);
        if(this->right_){
            #pragma omp task if(parallel)
            this->right_->traverse(func,parallel);
        }
    }

    // inorder tree traversal, printing each value
    void traverse(){
        traverse([] (auto& val){std::cout << val << std::endl;});
    }
};

int main(){
    // height of perfectly balanced binary tree
    const uint64_t m = 15;
    // number of elements in the perfectly balanced binary tree
    const uint64_t n = (1UL<<m)-1;
    // number of iterations within each task
    const uint64_t iterations = 1UL << 12;

    TIMERSTART(overall)

    TIMERSTART(alloc)
    Node<VALUE_T> nodes[n];
    TIMERSTOP(alloc)

    TIMERSTART(init)
    for(uint64_t i = (n-1); i > 0; i--){
        if(i > (n/2)-1){
            // bottommost row, no children
            nodes[i] = Node<VALUE_T>(i);
        }else{
            // not the bottommost row
            // left child is 2*i+1,righ child is 2*(i+1)
            // parent is (i-1)/2
            nodes[i] = Node<VALUE_T>(i,&nodes[2*i+1],&nodes[2*i+2]);
        }
    }
    // root node
    Node<VALUE_T> tree = Node<VALUE_T>(0,&nodes[1],&nodes[2]);
    nodes[0] = tree;
    TIMERSTOP(init)

    // TIMERSTART(print)
    // tree.traverse();
    // TIMERSTOP(print)

    TIMERSTART(sum)
    VALUE_T sum = 0;
    // this is a lambda closure capturing the variable sum form its
    // outer scope by using the [&] syntax
    tree.traverse([&] (auto &val){sum += val;});
    std::cout << (n*(n-1)/2) << " ?= " << sum <<std::endl;
    TIMERSTOP(sum)

    // auto func = [](auto &val){std::cout << val << std::endl;} ;
    auto func = [] (auto &val){
        for(uint64_t i = 0; i < iterations; i++){
            val = std::pow(val,1.1);
        }
    };

    TIMERSTART(sequential)
    tree.traverse(func);
    TIMERSTOP(sequential)

    TIMERSTART(parallel)
    #pragma omp parallel
    {
        #pragma omp single
        {
            #pragma omp task            
            tree.traverse(func,true);
            
        }
    }   // implicit barrier here
    TIMERSTOP(parallel)

    TIMERSTART(taskloop)
    #pragma omp parallel
    {        
        #pragma omp single
        {
            #pragma omp taskloop
                for(uint64_t i = 0;  i < n; i++){
                    func(nodes[i].value_);
                }            
        }   
    }   // implicit barrier here
    TIMERSTOP(taskloop)

    TIMERSTOP(overall)


    return 0;
}