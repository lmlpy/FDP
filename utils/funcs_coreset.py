import random

import torch
import torch.nn.functional as F
from tqdm import tqdm

def cosine_distance(x1, x2, chunk_size=100000):
    """Memory-efficient cosine distance computation"""
    x1, x2 = F.normalize(x1.half(), dim=1), F.normalize(x2.half(), dim=1)
    n = x1.size(0)
    distances = torch.zeros(n, x2.size(0), device=x1.device, dtype=torch.float16)
    for i in range(0, n, chunk_size):
        end = min(i + chunk_size, n)
        distances[i:end] = 1 - torch.mm(x1[i:end], x2.T)

    return distances


def nearest_center_labels(x, centers, chunk_size=16384):
    """Assign rows to centers without allocating the full N x K matrix."""
    x = F.normalize(x.half(), dim=1)
    centers = F.normalize(centers.half(), dim=1)
    labels = torch.empty(x.size(0), device=x.device, dtype=torch.long)
    for start in range(0, x.size(0), chunk_size):
        end = min(start + chunk_size, x.size(0))
        similarities = torch.mm(x[start:end], centers.T)
        labels[start:end] = similarities.argmax(dim=1)
    return labels


def kmeans(patches, k, dim_range, max_iter=50, chunk_size=16384):
    n, c = patches.shape
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= {n}, got {k}")
    start, end = dim_range
    if not 0 <= start < end <= c:
        raise ValueError(f"Invalid dim_range={dim_range} for feature dimension {c}")
    # Random initialization
    indices = torch.randperm(n, device=patches.device)[:k]
    centers = patches[indices].clone()
    for _ in tqdm(range(max_iter), desc="K-means iterations", leave=False):
        labels = nearest_center_labels(
            patches[:, start:end],
            centers[:, start:end],
            chunk_size=chunk_size,
        )
        # Update centers
        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(k, device=patches.device, dtype=patches.dtype)
        new_centers.index_add_(0, labels, patches)
        counts.index_add_(0, labels, torch.ones(n, device=patches.device, dtype=patches.dtype))
        nonempty = counts > 0
        new_centers[nonempty] = new_centers[nonempty] / counts[nonempty, None]
        new_centers[~nonempty] = centers[~nonempty]
        # Check convergence
        if torch.allclose(new_centers, centers, rtol=1e-4, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers

    return centers

def farthest_point_sampling(x, k, start=0, end=0):
    n, dim = x.shape
    # normlization
    x_norm = F.normalize(x[:, start:end].half(), p=2, dim=1)
    indices = []
    ramdon_idx = torch.randint(0, 1, (1,)).item() # 1 or n
    indices.append(ramdon_idx)
    min_distance = 1 - torch.mm(x_norm, x_norm[ramdon_idx:ramdon_idx + 1].T).squeeze()
    #print(min_distance.shape)
    for _ in tqdm(range(1, k), desc='fps sampling (cosine)'):
        next_idx = torch.argmax(min_distance).item()
        indices.append(next_idx)
        distance = 1 - torch.mm(x_norm[:], x_norm[next_idx:next_idx + 1].T).squeeze()
        #print(min_distance.shape, distance.shape)
        min_distance = torch.min(min_distance, distance)

    return x[indices].cpu()

def coreset(x, k):
    n, dim = x.shape

    return

if __name__ == "__main__":
    pass
