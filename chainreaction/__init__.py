"""ChainReaction-52K data generation: scene programs, Genesis simulation, Blender rendering, prompts, assembly.

Subpackages
    sim         mechanism programs (420 mechanisms in 44 families), world model, Genesis engine, gates, outcome labels
    sampling    reference implementation of the parameter expansion and of the render plans
    render      canonical side view (1280x720): visual layer, render specs, Blender scripts, encoding, local driver
    multiview   per-mechanism camera pools, visibility checks, extra views, local render driver (640x360)
    offcenter   off-center views in furnished rooms (640x360): assets, plans, colour policy, local render driver
    prompts     prompt fields of the metadata and the short prompt used for training
    assemble    side-view delivery, multiview / off-center assembly, merge, splits, benchmark selection
    frozen      small frozen inputs (calibration tables, camera pool, split and benchmark lists)

Entry points: python -m chainreaction.simulate | python -m chainreaction.render | python -m chainreaction.assemble
| python -m chainreaction.package; reader: chainreaction.dataset.
"""

__version__ = "1.0.0"
