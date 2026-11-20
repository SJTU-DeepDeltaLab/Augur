"""Rendering entry point: python -m chainreaction.render <command> [options]."""
from chainreaction._cli import dispatch

COMMANDS = {
    "sideview": ("chainreaction.render.sideview",
                 "final-round simulation + per-mechanism framing + Blender + encoding of the canonical side view (1280x720)"),
    "cam-pool": ("chainreaction.multiview.cam_pool", "per-mechanism pool of 40 cameras scored on reference clips"),
    "canonical-visibility": ("chainreaction.multiview.canonical_visibility",
                             "visibility check of the kept canonical views (no rendering)"),
    "multiview": ("chainreaction.multiview.render_views", "new views from the camera pool (640x360)"),
    "offcenter": ("chainreaction.offcenter.render_views", "off-center views in furnished rooms (640x360)"),
}

if __name__ == "__main__":
    raise SystemExit(dispatch("chainreaction.render", COMMANDS))
