import numpy as np
import time
import csv
import os


def benchmark_numpy(N, num_runs=5):
    # Create random matrices (outside timing)
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)

    # Warm-up run (VERY IMPORTANT)
    _ = A @ B

    times = []

    for _ in range(num_runs):
        start = time.perf_counter()
        C = A @ B
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    avg_time = sum(times) / len(times)
    return avg_time


def main():
    sizes = [256, 512, 1024, 2048]

    results = []

    print("NumPy CPU Matrix Multiplication Benchmark")
    print("----------------------------------------")

    for N in sizes:
        avg_time = benchmark_numpy(N)
        print(f"N={N:4d} -> Avg Time: {avg_time:.2f} ms")
        results.append([N, avg_time])

    # Save results for later plotting
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "..", "results")
    os.makedirs(results_dir, exist_ok=True)

    output_path = os.path.join(results_dir, "numpy_cpu_timings.csv")

    with open(output_path, "w", newline="") as f:
     writer = csv.writer(f)
     writer.writerow(["Matrix_Size", "Time_ms"])
     writer.writerows(results)

if __name__ == "__main__":
    main()
