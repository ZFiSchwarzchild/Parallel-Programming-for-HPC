#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <iostream>
#include <mpi.h>

void ReadInput(std::string file, int rows, int cols, float* data){
    // checkboard
    for(int i = 0; i < rows; i++){
        for(int j = 0; j < cols; j++){
            data[i*cols+j] = (i/121 + j/121) % 2;
        }
    }
}

void PrintOutput(std::string file, int rows, int cols, float* data){
    FILE* fp = fopen(file.c_str(),"wb");
    if(fp == NULL){
        std::cout << "ERROR: could not open file " << file << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    for(int i = 0; i < rows; i++){
        for(int j = 0; j < cols; j++){
            fprintf(fp,"%f ",data[i*cols+j]);
        }
        fprintf(fp,"\n");
    }
    fclose(fp);
}

int main(int argc, char* argv[]){
    MPI_Init(&argc,&argv);

    int numP, myId;
    MPI_Comm_size(MPI_COMM_WORLD,&numP);
    MPI_Comm_rank(MPI_COMM_WORLD,&myId);

    if(argc < 7){
        if(!myId){
            std::cout << "ERROR: the syntax of the program " << argv[0] << " is: " << std::endl
                        << "inputMatA inputMatB outputMatC m k n " << std::endl;
        }
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    std::string inputFileA = argv[1]; 
    std::string inputFileB = argv[2];
    std::string outputFileC = argv[3];
    int m = atoi(argv[4]);
    int k = atoi(argv[5]);
    int n = atoi(argv[6]);

    if((m < 1) || (n < 1) || (k < 1)){
        if(!myId){
            std::cout << "ERROR: the number of 'm' 'k' and 'n'l cols must be higher than 0" << std::endl;
        }
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    if(n % numP){
        if(!myId){
            std::cout << "ERROR: n ( " << n << " )" << " must be divisible by numP ( " << numP << " )" << std::endl;
        }
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    // A is replicated in all the processes
    float* A = new float[m*k];
    float* B =  nullptr;
    float* C = nullptr;


    // Only one process read the data from the files and broadcasts the data
    if(!myId){
        ReadInput(inputFileA,m,k,A);
        B = new float[k*n];
        ReadInput(inputFileB,k,n,B);
        C = new float[m*n];
    }

    // the computation is divided by columns
    int blockCols = n / numP;

    // Create the datatype of column
    MPI_Datatype colTypeB;
    MPI_Type_vector(k,blockCols,n,MPI_FLOAT,&colTypeB);
    MPI_Type_commit(&colTypeB);

    MPI_Datatype colTypeC;
    MPI_Type_vector(m,blockCols,n,MPI_FLOAT,&colTypeC);
    MPI_Type_commit(&colTypeC);

    // Measure the current time
    double start = MPI_Wtime();

    float* myB = new float[k*blockCols];
    float* myC = new float[m*blockCols]();

    // Boardcast the input matrix A
    MPI_Bcast(A,m*k,MPI_FLOAT,0,MPI_COMM_WORLD);

    // ---------- 分发 B（允许 rank 0 给自己发） ----------
    {
        MPI_Status status;
        MPI_Request* reqs = new MPI_Request[numP + 1];
        int nreqs= 0;
        
        MPI_Irecv(myB,k*blockCols,MPI_FLOAT,0,0,MPI_COMM_WORLD,&reqs[nreqs++]);
        // Scatter the input matrix B
        if(!myId){
            for(int dest = 0; dest < numP ; dest++){
                MPI_Isend(&B[dest*blockCols], 1, colTypeB, dest, 0, MPI_COMM_WORLD,&reqs[nreqs++]);
            }
        }
    
        MPI_Waitall(nreqs,reqs,MPI_STATUSES_IGNORE);
        delete [] reqs;    
    }      

    // The multipication of the submatrices
    for(int i = 0; i < m; i++){
        for(int j = 0; j < blockCols; j++){
            // myC[i*blockCols+j] = 0.0;
            for(int l = 0; l < k; l++){
                myC[i*blockCols+j] += A[i*k+l] * myB[l*blockCols+j];
            }
        }
    }

    // Only process 0 writes
    // Gather the final matrix to the memory of process 0
    // MPI_Isend(myC,1,colTypeC,0,0,MPI_COMM_WORLD,&req);
    // ---------- 收集 C（允许 rank 0 给自己发） ----------
    {
        MPI_Request sendReq;
        MPI_Request* recvReqs = nullptr;
        int nrecv = 0;   

        if(!myId){
            recvReqs = new MPI_Request[numP];
            for(int src = 0; src < numP; src++){
                MPI_Irecv(&C[src*blockCols], 1, colTypeC, src, 0,
                    MPI_COMM_WORLD,&recvReqs[nrecv++]);
            }
        }
        // 2) 所有进程 post 发送，包括 rank 0 给自己
        MPI_Isend(myC, m*blockCols, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, &sendReq);
        // 3) 等待自己的发送完成
        MPI_Wait(&sendReq, MPI_STATUS_IGNORE);
        // 4) rank 0 等待所有接收完成，否则 C 可能还没写完就 PrintOutput
        if(!myId){
            MPI_Waitall(nrecv, recvReqs, MPI_STATUSES_IGNORE);
            delete[] recvReqs;
        }
    }
    

    // Measure the current time
    double end = MPI_Wtime();

    MPI_Type_free(&colTypeB);
    MPI_Type_free(&colTypeC);

    if(!myId){
        std::cout << "Time with " << numP << " processes: " 
                    << end - start << " seconds" << std::endl;
        PrintOutput(outputFileC,m,n,C);
        delete [] B;
        delete [] C;
    }

    MPI_Barrier(MPI_COMM_WORLD);

    delete [] A;
    delete [] myB;
    delete [] myC;

    // terminate MPI
    MPI_Finalize();
    return 0;
}

// rank 0 给自己发消息，如何避免死锁
// 核心原则
// 自己给自己发消息本身是合法的，但必须满足：
// 接收必须先于（或同时于）发送被 post 出来，并且绝不能在接收自己之前阻塞等待发送完成。

// 两种典型死锁写法：
// // ❌ 错误 1：阻塞 Send 给自己
// MPI_Send(buf, ..., 0, ...);   // 等自己 Recv，但自己还没 Recv → 死锁
// MPI_Recv(buf, ..., 0, ...);

// // ❌ 错误 2：Isend 后先 Wait 再 Recv 自己
// MPI_Isend(buf, ..., 0, ..., &req);
// MPI_Wait(&req, ...);          // 等发送完成，但接收还没 post → 大消息死锁
// MPI_Recv(buf, ..., 0, ...);

// 正确模式：
// // ✅ 先 post Irecv，再 post Isend（包括给自己），最后一起 Wait
// MPI_Irecv(..., 0, ..., &recvReq);
// MPI_Isend(..., 0, ..., &sendReq);
// MPI_Wait(&sendReq, MPI_STATUS_IGNORE);
// MPI_Wait(&recvReq, MPI_STATUS_IGNORE);


// 分发 B 的正确写法（rank 0 发给包括自己的所有进程）
// 原来的错误是 rank 0 先 Waitall 等发送完成，再 Recv 自己——接收还没 post，发送无法完成。
// 正确写法：所有进程先 Irecv，rank 0 再 Isend（包括给自己），最后统一 Waitall。
// {
//     MPI_Request* reqs = new MPI_Request[numP + 1];
//     int nreqs = 0;

//     // 1) 所有进程先 post 接收
//     MPI_Irecv(myB, k * blockCols, MPI_FLOAT, 0, 0,
//               MPI_COMM_WORLD, &reqs[nreqs++]);

//     // 2) rank 0 post 所有发送，包括 dest = 0（给自己）
//     if (!myId) {
//         for (int dest = 0; dest < numP; dest++) {
//             MPI_Isend(&B[dest * blockCols], 1, colTypeB, dest, 0,
//                       MPI_COMM_WORLD, &reqs[nreqs++]);
//         }
//     }

//     // 3) 一起等待：rank 0 给自己的 Isend 与自己的 Irecv 相互匹配
//     MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
//     delete[] reqs;
// }

// 关键点：
// Irecv 先 post，Isend 后 post，所以 rank 0 给自己 Isend 时，匹配的 Irecv 已经在挂起状态。
// 不用先 Wait 发送再 Recv，所有请求在同一 Waitall 中完成。


// 收集 C 的正确写法（所有进程发给 rank 0，rank 0 从包括自己的所有进程收）
// {
//     MPI_Request sendReq;
//     MPI_Request* recvReqs = nullptr;
//     int nrecv = 0;

//     // 1) rank 0 先 post 所有接收，包括 src = 0（从自己收）
//     if (!myId) {
//         recvReqs = new MPI_Request[numP];
//         for (int src = 0; src < numP; src++) {
//             MPI_Irecv(&C[src * blockCols], 1, colTypeC, src, 0,
//                       MPI_COMM_WORLD, &recvReqs[nrecv++]);
//         }
//     }

//     // 2) 所有进程 post 发送，包括 rank 0 给自己
//     MPI_Isend(myC, m * blockCols, MPI_FLOAT, 0, 0,
//               MPI_COMM_WORLD, &sendReq);

//     // 3) 等待发送完成
//     MPI_Wait(&sendReq, MPI_STATUS_IGNORE);

//     // 4) rank 0 等待所有接收完成
//     if (!myId) {
//         MPI_Waitall(nrecv, recvReqs, MPI_STATUSES_IGNORE);
//         delete[] recvReqs;
//     }
// }

// 关键点：

// rank 0 的 Irecv(src=0) 先 post，然后自己再 Isend 给自己，匹配成功。
// rank 0 的 src=0 接收目标 &C[0] 用 colTypeC（m 行、blockCols 列、行距 n），与发送端 myC 的 m*blockCols 个连续 float 签名数量相同，MPI 能正确匹配。
// rank 0 不再用循环 MPI_Recv，改为 Irecv 数组 + Waitall，同时也避免了"先收别人、最后收自己"的顺序依赖。


// 4️⃣ 补充：自发送 vs 本地拷贝
// 自发送能工作但没必要。更简洁、更高效、更没有死锁风险的做法是：
// // rank 0 的第 0 块直接 memcpy，不经过 MPI
// if(!myId){
//     for(int i = 0; i < k; i++)
//         for(int j = 0; j < blockCols; j++)
//             myB[i*blockCols + j] = B[i*n + j];
// } else {
//     MPI_Recv(myB, k*blockCols, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
// }