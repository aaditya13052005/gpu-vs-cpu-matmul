#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <random>

// Function to generate random float matrix
void generate_matrix(std::vector<std::vector<float>> &M, int N) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0, 1.0);

    for(int i = 0; i < N; i++)
        for(int j = 0; j < N; j++)
            M[i][j] = dis(gen);
}

// Naive matrix multiplication
void matmul(const std::vector<std::vector<float>> &A,
            const std::vector<std::vector<float>> &B,
            std::vector<std::vector<float>> &C, int N) {

    for(int i = 0; i < N; i++)
        for(int j = 0; j < N; j++) {
            C[i][j] = 0.0f;
            for(int k = 0; k < N; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
}

int main() {
    std::vector<int> sizes = {256, 512, 1024, 2048};
    std::ofstream csv("cpp_cpu_timings.csv");
    csv << "Matrix_Size,Time_ms\n";

    for(int N : sizes) {
        std::vector<std::vector<float>> A(N, std::vector<float>(N));
        std::vector<std::vector<float>> B(N, std::vector<float>(N));
        std::vector<std::vector<float>> C(N, std::vector<float>(N));

        generate_matrix(A, N);
        generate_matrix(B, N);

        // Warm-up
        matmul(A, B, C, N);

        // Timing
        auto start = std::chrono::high_resolution_clock::now();
        matmul(A, B, C, N);
        auto end = std::chrono::high_resolution_clock::now();

        double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::cout << "N=" << N << " -> Time: " << elapsed_ms << " ms" << std::endl;
        csv << N << "," << elapsed_ms << "\n";
    }

    csv.close();
    return 0;
}
