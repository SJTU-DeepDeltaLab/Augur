"""Assembly entry point: python -m chainreaction.assemble <command> [options]."""
from chainreaction._cli import dispatch

COMMANDS = {
    "deliver-sideview": ("chainreaction.assemble.deliver_sideview", "side-view delivery index (one render layer per mechanism)"),
    "regen-prompts": ("chainreaction.prompts.regen_sideview", "side-view prompt fields + five checks"),
    "label-recheck": ("chainreaction.assemble.label_recheck", "outcome re-check of the unreliable label families"),
    "apply-prompts": ("chainreaction.prompts.apply_sideview", "write prompts, outcome_recheck and known_issues into the index"),
    "remove-rows": ("chainreaction.assemble.remove_rows", "remove rows by defect code (with an expected count)"),
    "pack-sideview": ("chainreaction.assemble.pack_sideview", "lay out the side-view dataset directory"),
    "split": ("chainreaction.assemble.split", "outcome-stratified train/val/test split of the side-view scenes"),
    "multiview": ("chainreaction.assemble.multiview", "assemble canonical views + new views into one data root"),
    "offcenter": ("chainreaction.assemble.offcenter", "assemble the off-center views (delta root)"),
    "merge": ("chainreaction.assemble.merge", "merge data roots (multiview root + off-center delta)"),
    "benchmark": ("chainreaction.assemble.benchmark", "select the benchmark videos from an assembled root"),
    "finalize": ("chainreaction.assemble.finalize", "write splits/split.json and splits/benchmark.txt (last step)"),
}

if __name__ == "__main__":
    raise SystemExit(dispatch("chainreaction.assemble", COMMANDS))
