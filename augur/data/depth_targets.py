"""Depth targets: rendered axial depth replaces the analytic background depth where it is reliable."""
import torch


def repair_background_depth(original, objects, axial_depth, pixel_labels, z_ref):
    Hc, Wc = original.shape
    assert axial_depth.shape == pixel_labels.shape == (Hc * 4, Wc * 4)
    assert z_ref > 0

    def blocks(value):
        return value.reshape(Hc, 4, Wc, 4).permute(0, 2, 1, 3).reshape(Hc, Wc, 16)

    depths, labels = blocks(axial_depth), blocks(pixel_labels)
    background_pixels = (labels < 0) & torch.isfinite(depths) & (depths > 0) & (depths < 1e8)
    count = background_pixels.sum(-1)
    # Mask before multiplication, since inf*0 is NaN.
    clean = torch.where(background_pixels, depths, torch.zeros_like(depths))
    measured = clean.sum(-1) / count.clamp_min(1) / z_ref
    background = objects < 0
    reliable = background & (count > 0)
    result = torch.where(reliable, measured, original)
    result = torch.where(background & ~reliable, torch.full_like(result, 1e6), result)
    valid = (objects >= 0) & torch.isfinite(original) & (original > 0)
    return result, valid | reliable
