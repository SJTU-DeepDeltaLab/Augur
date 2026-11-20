"""Plan diagnostics on complete (time, height, width, xyz) fields (validation of the physicist)."""
import torch


@torch.no_grad()
def object_motion_metrics(reference, prediction, mask, threshold_px=5.):
    assert reference.ndim == 4 and reference.shape == prediction.shape
    assert reference.shape[-1] == 3 and mask.shape == reference.shape[1:3]
    assert mask.dtype == torch.bool and bool(mask.any())
    # Slice XY before applying a two-dimensional boolean mask. Combining both
    # in a single advanced-index expression slices a spatial dimension instead.
    ref_points = reference[..., :2][:, mask]
    pred_points = prediction[..., :2][:, mask]
    assert torch.isfinite(ref_points).all() and torch.isfinite(pred_points).all()
    rm = ref_points.norm(dim=-1).median(1).values.max()
    pm = pred_points.norm(dim=-1).median(1).values.max()
    # Point norms preserve rotation even when median displacement cancels.
    ref = ref_points.median(1).values
    pred = pred_points.median(1).values
    rv = ref[ref.norm(dim=-1).argmax()]
    pv = pred[pred.norm(dim=-1).argmax()]
    cosine = float((rv @ pv) / (rv.norm() * pv.norm()).clamp_min(1e-12))
    defined = bool(rm > threshold_px and rv.norm() > threshold_px)
    return {'truth_moving': bool(rm > threshold_px),
            'predicted_moving': bool(pm > threshold_px),
            'direction_defined': defined,
            'moving_and_direction_correct': bool(pm > threshold_px and cosine > .5) if defined else None,
            'cosine': cosine, 'reference_max_px': float(rm), 'predicted_max_px': float(pm)}
