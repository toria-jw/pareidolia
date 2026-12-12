"""Optional stages listed in pipeline.EXTRA_STAGES.

Each module provides run(draft: Draft, render: Render) -> None and may change the draft;
render(draft) re-bakes the clips after a params change.
"""
