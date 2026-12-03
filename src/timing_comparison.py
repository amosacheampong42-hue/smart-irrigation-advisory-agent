"""
Week 1: Compare a Python loop with vectorised NumPy.
The calculation is deliberately repeated many times so timing is measurable.
"""
import time
import numpy as np

def loop_calculation(moisture, rainfall, temperature):
    results = []
    for i in range(len(moisture)):
        effective_rain = 0.80 * rainfall[i]
        loss = 0.20 + 0.03 * max(temperature[i] - 20.0, 0.0)
        results.append(np.clip(moisture[i] + effective_rain - loss, 0.0, 100.0))
    return np.array(results)

def vector_calculation(moisture, rainfall, temperature):
    effective_rain = 0.80 * rainfall
    loss = 0.20 + 0.03 * np.maximum(temperature - 20.0, 0.0)
    return np.clip(moisture + effective_rain - loss, 0.0, 100.0)

def main():
    rng = np.random.default_rng(42)  # fixed seed for reproducibility
    number_of_fields = 100_000
    moisture = rng.uniform(10, 90, number_of_fields)
    rainfall = rng.uniform(0, 10, number_of_fields)
    temperature = rng.uniform(20, 40, number_of_fields)

    # Warm-up calls
    loop_calculation(moisture[:100], rainfall[:100], temperature[:100])
    vector_calculation(moisture[:100], rainfall[:100], temperature[:100])

    repeats = 10
    start = time.perf_counter()
    for _ in range(repeats):
        loop_result = loop_calculation(moisture, rainfall, temperature)
    loop_seconds = (time.perf_counter() - start) / repeats

    start = time.perf_counter()
    for _ in range(repeats):
        vector_result = vector_calculation(moisture, rainfall, temperature)
    vector_seconds = (time.perf_counter() - start) / repeats

    print("\nLOOP VS VECTORIZED NUMPY")
    print("-" * 48)
    print(f"Number of fields: {number_of_fields:,}")
    print(f"Average loop time:       {loop_seconds:.6f} seconds")
    print(f"Average NumPy time:       {vector_seconds:.6f} seconds")
    print(f"Results match:            {np.allclose(loop_result, vector_result)}")
    if vector_seconds > 0:
        print(f"Approximate speed-up:     {loop_seconds / vector_seconds:.2f}x")

if __name__ == "__main__":
    main()
