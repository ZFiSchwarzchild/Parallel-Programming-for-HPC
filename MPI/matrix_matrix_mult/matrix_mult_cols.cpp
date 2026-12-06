#include <stdlib.h>
#include <stdio.h>
#include <string.h>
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

    // A is replicated in all the processes
    float* A = new float[m*k];
    float* B ;
    float* C ;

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
    MPI_Datatype colTypeC;
    MPI_Type_vector(k,blockCols,n,MPI_FLOAT,&colTypeB);
    MPI_Type_commit(&colTypeB);
    MPI_Type_vector(k,blockCols,n,MPI_FLOAT,&colTypeC);
    MPI_Type_commit(&colTypeC);

    // Measure the current time
    double start = MPI_Wtime();

    float* myB = new float[k*blockCols];
    float* myC = new float[m*blockCols]();

    // Boardcast the input matrix A
    MPI_Bcast(A,m*k,MPI_FLOAT,0,MPI_COMM_WORLD);

    MPI_Status status;
    MPI_Request req;

    // Scatter the input matrix B
    if(!myId){
        for(int i = numP - 1; i >= 0; i--){
            MPI_Isend(&B[i*blockCols],1,colTypeB,i,0,MPI_COMM_WORLD,&req);
        }
    }

    MPI_Recv(myB,k*blockCols,MPI_FLOAT,0,0,MPI_COMM_WORLD,&status);

    // The multipication of the submatrices
    for(int i = 0; i < m; i++){
        for(int j = 0; j < blockCols; j++){
            myC[i*blockCols+j] = 0.0;
            for(int l = 0; i < k; l++){
                myC[i*blockCols+j] += A[i*k+l] * myB[l*blockCols+j];
            }
        }
    }

    // Only process 0 writes
    // Gather the final matrix to the memory of process 0
    // MPI_Isend(myC,1,colTypeC,0,0,MPI_COMM_WORLD,&req);
    MPI_Isend(myC, m*blockCols, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, &req);

    if(!myId){
        for(int i = numP-1; i >=0; i--){
            MPI_Recv(&C[i*blockCols],1,colTypeC,i,0,MPI_COMM_WORLD,&status);
        }
    }

    // Measure the current time
    double end = MPI_Wtime();

    MPI_Type_free(&colTypeB);
    MPI_Type_free(&colTypeC);

    if(!myId){
        std::cout << "Time with " << numP << " processes: " << end - start << " seconds" << std::endl;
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