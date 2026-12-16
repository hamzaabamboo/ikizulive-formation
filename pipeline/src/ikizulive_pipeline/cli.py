from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from .gpu_stages import TRACKERS
from .paths import OUTPUT_ROOT
from .process import RunConfig, process, summarize
from .stage_state import STAGES

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Ikizulive formation pipeline")


@app.command("process")
def process_command(
    video_ids: Annotated[list[str], typer.Argument(help="YouTube video ids; GPU stages share one Colab runtime per stage")],
    gpu: Annotated[str, typer.Option(help="Colab accelerator")] = "T4",
    force: Annotated[Optional[str], typer.Option(help=f"Re-run from this stage onward: {', '.join(STAGES)}")] = None,
    until: Annotated[str, typer.Option(help="Last stage to run")] = STAGES[-1],
    tracker: Annotated[str, typer.Option(help=f"Detection and pose tracker: {', '.join(TRACKERS)}")] = "mhmr2",
    root: Annotated[Path, typer.Option(help="Output root holding one folder per video")] = OUTPUT_ROOT,
    colab_session: Annotated[Optional[str], typer.Option(help="Run GPU stages on this already running Colab session instead of creating one")] = None,
) -> None:
    for name in (force, until):
        if name is not None and name not in STAGES:
            raise typer.BadParameter(f"unknown stage {name}; choose from {', '.join(STAGES)}")
    if tracker not in TRACKERS:
        raise typer.BadParameter(f"unknown tracker {tracker}; choose from {', '.join(TRACKERS)}")
    cfg = RunConfig(gpu=gpu, tracker=tracker, colab_session=colab_session, force=force, until=until)
    targets = process(video_ids, cfg, root)
    summary = [summarize(t) for t in targets]
    print(json.dumps({"videos": summary, "colab": cfg.gpu_reports}, indent=1, ensure_ascii=False))
    if any("error" in s or s.get("invariants_pass") is False for s in summary):
        raise typer.Exit(code=1)


@app.command("status")
def status_command(video_ids: Annotated[list[str], typer.Argument()]) -> None:
    from .paths import VideoPaths
    from .stage_state import StageState

    for vid in video_ids:
        state = StageState(VideoPaths(vid).state)
        print(vid, {s: state.data[s]["finished_at"] for s in STAGES if s in state.data})


if __name__ == "__main__":
    app()
