"""Geometric matching utilities required by MPDRNet."""

import itertools

import numpy as np
import torch


def triangle_lengths(points, pairs):
    batch, point_count, pair_count, _ = pairs.shape
    device = points.device
    offsets = (
        torch.arange(batch, device=device)
        .reshape(batch, 1, 1, 1)
        .repeat(1, point_count, pair_count, 3)
        * point_count
    )
    pairs = (pairs.to(device) + offsets).reshape(-1, pair_count, 3)
    points = points.reshape(-1, 3)
    lengths = torch.zeros(
        (batch * point_count, pair_count, 3), device=device, dtype=points.dtype
    )
    lengths[:, :, 0] = torch.linalg.vector_norm(
        points[pairs[:, :, 0]] - points[pairs[:, :, 1]], dim=-1
    )
    lengths[:, :, 1] = torch.linalg.vector_norm(
        points[pairs[:, :, 1]] - points[pairs[:, :, 2]], dim=-1
    )
    lengths[:, :, 2] = torch.linalg.vector_norm(
        points[pairs[:, :, 0]] - points[pairs[:, :, 2]], dim=-1
    )
    lengths = lengths.reshape(batch, point_count, pair_count, 3)
    return torch.sort(lengths, dim=-1).values.squeeze(-2)


def get_geometric_structure(points, height=None, width=None):
    """Build distance, angle and triangle-length embeddings."""
    if points.ndim == 3 and points.shape[-1] != 3:
        batch, _, point_count = points.shape
        if height is None or width is None:
            height = int(point_count**0.5)
            width = height
            if height * width != point_count:
                raise ValueError("Point count must be square when H/W are omitted.")
        rows = torch.linspace(0, 1, height, device=points.device)
        columns = torch.linspace(0, 1, width, device=points.device)
        row_coordinates = rows[:, None].repeat(1, width).reshape(-1)
        column_coordinates = columns[None, :].repeat(height, 1).reshape(-1)
        coordinates = torch.stack(
            (row_coordinates, column_coordinates, torch.zeros_like(row_coordinates)),
            dim=1,
        )
        points = coordinates.unsqueeze(0).repeat(batch, 1, 1)
    elif points.ndim == 4:
        batch, _, height, width = points.shape
        rows = torch.linspace(0, 1, height, device=points.device)
        columns = torch.linspace(0, 1, width, device=points.device)
        row_coordinates = rows[:, None].repeat(1, width).reshape(-1)
        column_coordinates = columns[None, :].repeat(height, 1).reshape(-1)
        coordinates = torch.stack(
            (row_coordinates, column_coordinates, torch.zeros_like(row_coordinates)),
            dim=1,
        )
        points = coordinates.unsqueeze(0).repeat(batch, 1, 1)

    with torch.no_grad():
        batch, point_count, _ = points.shape
        differences = points.unsqueeze(1) - points.unsqueeze(2)
        distance = torch.linalg.vector_norm(differences, dim=-1)
        neighbours = distance.topk(k=3, dim=2, largest=False).indices[:, :, 1:]
        gather_index = neighbours.unsqueeze(3).expand(batch, point_count, 2, 3)
        expanded = points.unsqueeze(1).expand(batch, point_count, point_count, 3)
        neighbour_points = torch.gather(expanded, dim=2, index=gather_index)
        reference_vectors = neighbour_points.sum(dim=-2) - points
        anchor_vectors = differences
        reference_vectors = reference_vectors.unsqueeze(2).expand_as(anchor_vectors)
        sine = torch.linalg.vector_norm(
            torch.cross(reference_vectors, anchor_vectors, dim=-1), dim=-1
        )
        cosine = torch.sum(reference_vectors * anchor_vectors, dim=-1)
        angles = torch.atan2(sine, cosine)

        point_index = (
            torch.arange(point_count, device=points.device)
            .reshape(1, -1, 1)
            .repeat(batch, 1, 1)
            .unsqueeze(-1)
        )
        pair_indices = list(itertools.combinations(range(2), 2))
        neighbour_pairs = neighbours[:, :, pair_indices]
        pairs = torch.cat((point_index, neighbour_pairs), dim=-1)
        lengths = triangle_lengths(points, pairs)
        triangle_map = torch.sqrt(
            (lengths.unsqueeze(1) - lengths.unsqueeze(2)).square()
        ).sum(dim=-1)

    return torch.cat(
        (distance[..., None], angles[..., None], triangle_map[..., None]), dim=-1
    )


def squared_distance(first, second):
    first_norm = first.square().sum(dim=1, keepdim=True)
    second_norm = second.square().sum(dim=1, keepdim=True)
    inner = torch.matmul(first.float(), second.float().T)
    return first_norm - 2 * inner + second_norm.T


def distance(first, second):
    return torch.sqrt(squared_distance(first, second).clamp_min(0))


def representative_neighbour_distance(distance_matrix):
    matrix = distance_matrix.clone()
    diagonal = torch.arange(matrix.shape[0], device=matrix.device)
    matrix[diagonal, diagonal] = torch.inf
    return matrix.min(dim=1).values.median().detach().cpu().numpy()


def guess_best_alpha_torch(points, dim_num=3, transpose=None):
    if (points.shape[1] != dim_num and transpose is None) or transpose:
        points = points.T
    if points.shape[1] != dim_num:
        raise ValueError("Unexpected feature dimension.")
    return 0.1 * representative_neighbour_distance(distance(points, points)) + 1e-8


def continuous_distance(first, second):
    first = first.float()
    second = second.float()
    first_norm = first.square().sum(dim=-1, keepdim=True)
    second_norm = second.square().sum(dim=-1, keepdim=True)
    result = (
        -2 * torch.matmul(first, second.transpose(-2, -1))
        + second_norm.transpose(-2, -1)
        + first_norm
    )
    return result.clamp_min_(1e-30).sqrt_()


def feature_distance(first, second, feature_dimension):
    if first.shape[-1] != feature_dimension:
        first = first.transpose(-2, -1)
    if second.shape[-1] != feature_dimension:
        second = second.transpose(-2, -1)
    return continuous_distance(first.double().contiguous(), second.double().contiguous())


def soft_argmin_rows(values, temperature, epsilon=1e-12):
    logits = -values.double() / torch.as_tensor(
        temperature, device=values.device, dtype=torch.float64
    )
    exponential = torch.exp(logits - logits.max())
    return exponential / (exponential.sum(dim=1, keepdim=True) + epsilon)


def soft_BBS_loss_torch(
    target,
    source,
    temperature,
    points_dim=None,
    return_mat=False,
    transpose=None,
):
    feature_dimension = points_dim or 64
    if (target.shape[1] != feature_dimension and transpose is None) or transpose:
        target = target.T
    if (source.shape[1] != feature_dimension and transpose is None) or transpose:
        source = source.T
    distances = feature_distance(target, source, feature_dimension)
    rows = soft_argmin_rows(distances, temperature).squeeze()
    columns = soft_argmin_rows(distances.T, temperature).squeeze().T
    best_buddies = rows * columns
    if return_mat:
        return best_buddies
    mean_samples = np.mean((target.shape[0], source.shape[0]))
    return (-best_buddies.sum() / mean_samples).view(1)
