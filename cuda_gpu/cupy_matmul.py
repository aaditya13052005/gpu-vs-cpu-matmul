import cupy as cp
import time
import csv

sizes = [256, 512, 1024, 2048]
runs_per_size = 3

# Open CSV to write results
with open('cuda_gpu/cupy_times_memory.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Matrix_Size', 'Time_ms', 'Memory_MB'])

    for N in sizes:
        # Allocate random matrices on GPU
        A = cp.random.rand(N, N, dtype=cp.float32)
        B = cp.random.rand(N, N, dtype=cp.float32)

        # Force warm-up
        C = cp.dot(A, B)
        cp.cuda.Stream.null.synchronize()

        total_time = 0.0
        for _ in range(runs_per_size):
            start = time.time()
            C = cp.dot(A, B)
            cp.cuda.Stream.null.synchronize()
            end = time.time()
            total_time += (end - start) * 1000  # convert to ms

        avg_time = total_time / runs_per_size

        # GPU memory usage in MB (all allocated arrays)
        memory_bytes = cp.cuda.memory_allocated()
        memory_mb = memory_bytes / (1024 ** 2)

        print(f"Matrix Size: {N}, Avg GPU Time: {avg_time:.3f} ms, Memory: {memory_mb:.2f} MB")
        writer.writerow([N, f"{avg_time:.3f}", f"{memory_mb:.2f}"])
