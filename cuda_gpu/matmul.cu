#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <chrono>

// CUDA kernel for matrix multiplication
__global__ void matmul_kernel(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < N && col < N) {
        float sum = 0.0f;
        for(int k = 0; k < N; k++)
            sum += A[row*N + k] * B[k*N + col];
        C[row*N + col] = sum;
    }
}

int main() {
    int sizes[] = {256, 512, 1024, 2048};
    int num_sizes = sizeof(sizes)/sizeof(sizes[0]);
    int runs_per_size = 3;

    std::ofstream csv("cuda_times.csv");
    csv << "Matrix_Size,Time_ms\n";

    for(int s=0; s<num_sizes; s++){
        int N = sizes[s];
        size_t size_bytes = N*N*sizeof(float);

        // Allocate host memory
        float *h_A = new float[N*N];
        float *h_B = new float[N*N];
        float *h_C = new float[N*N];

        // Initialize matrices
        for(int i=0;i<N*N;i++){
            h_A[i] = static_cast<float>(rand()) / RAND_MAX;
            h_B[i] = static_cast<float>(rand()) / RAND_MAX;
        }

        // Allocate device memory
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, size_bytes);
        cudaMalloc(&d_B, size_bytes);
        cudaMalloc(&d_C, size_bytes);

        cudaMemcpy(d_A, h_A, size_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, size_bytes, cudaMemcpyHostToDevice);

        dim3 threadsPerBlock(16,16);
        dim3 numBlocks((N + threadsPerBlock.x - 1)/threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1)/threadsPerBlock.y);

        // Warm-up run (not timed)
        matmul_kernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        float total_time = 0.0f;

        for(int run=0; run<runs_per_size; run++){
            auto start = std::chrono::high_resolution_clock::now();
            matmul_kernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
            cudaDeviceSynchronize();  // Wait for kernel to finish
            auto end = std::chrono::high_resolution_clock::now();

            float ms = std::chrono::duration<float, std::milli>(end - start).count();
            total_time += ms;
        }

        float avg_time = total_time / runs_per_size;

        // Copy result to host (optional, forces GPU to finish)
        cudaMemcpy(h_C, d_C, size_bytes, cudaMemcpyDeviceToHost);

        std::cout << "Matrix Size: " << N << ", Avg CUDA Kernel Time: " << avg_time << " ms\n";
        csv << N << "," << avg_time << "\n";

        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        delete[] h_A; delete[] h_B; delete[] h_C;
    }

    csv.close();
    return 0;
}
