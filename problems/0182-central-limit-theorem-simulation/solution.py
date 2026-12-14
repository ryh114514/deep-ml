import numpy as np

def simulate_clt(distribution: str, n: int, runs: int = 10000, seed: int = 42) -> dict:
    np.random.seed(seed)

    if distribution == 'uniform':
        samples = np.random.uniform(0, 1, size=(runs, n))
        mu, sigma = 0.5, 1.0 / np.sqrt(12)
    elif distribution == 'exponential':
        samples = np.random.exponential(1.0, size=(runs, n))
        mu, sigma = 1.0, 1.0
    elif distribution == 'bernoulli':
        samples = (np.random.rand(runs, n) < 0.3).astype(float)
        mu, sigma = 0.3, np.sqrt(0.3 * 0.7)
    else:
        raise ValueError(f"Unknown distribution: {distribution!r}")

    sample_means = samples.mean(axis=1)

    # 标准化：(X̄ - μ) / (σ/√n)
    standardized = (sample_means - mu) / (sigma / np.sqrt(n))

    return {
        'mean': float(standardized.mean()),
        'std':  float(standardized.std(ddof=1)),
    }