"""Visualization components for saved NeuroVoxel statistical maps."""

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import streamlit as st
from nibabel.loadsave import (
    load as nib_load,  # pyright: ignore[reportUnknownVariableType]
)
from nilearn.plotting import (  # pyright: ignore[reportMissingTypeStubs]
    view_img,  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
)

from neurovoxel.utils.viz import dual_coded_viz

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image


def _find_stat_map(
    output_dir: Path,
    map_paths: list[str],
    stat_name: str,
) -> Path | None:
    """Find one saved statistic map for a tested variable."""
    suffix = f"_stat-{stat_name}_map.nii.gz"
    return next(
        (
            output_dir / map_path
            for map_path in map_paths
            if Path(map_path).name.endswith(suffix)
        ),
        None,
    )


def render_visualization(
    statistical_maps: dict[str, list[str]],
    output_dir: Path,
    bg_img_path: str | Path | None,
) -> None:
    """Render previews from saved maps without keeping OLS arrays in state."""
    background_img = (
        cast("Nifti1Image", nib_load(str(bg_img_path)))
        if bg_img_path is not None
        else None
    )

    for variable, map_paths in statistical_maps.items():
        t_map = _find_stat_map(output_dir, map_paths, "t")
        if t_map is None:
            st.warning(f"No t-statistic map was saved for {variable}.")
            continue

        left, right = st.columns(2)
        with left:
            html_view = cast("Any", view_img)(
                str(t_map),
                black_bg=True,
                bg_img=bg_img_path,
                opacity=0.5,
                title=escape(f"t-stat for {variable}"),
            )
            st.iframe(
                html_view.get_standalone(),  # pyright: ignore[reportUnknownMemberType]
                width=650,
                height=250,
                alt=f"Interactive t-statistic map for {variable}",
            )

        beta_map = _find_stat_map(output_dir, map_paths, "beta")
        logp_map = _find_stat_map(output_dir, map_paths, "logpmaxt")
        with right:
            if beta_map is None or logp_map is None:
                st.warning(
                    f"Beta and corrected p-value maps were not saved for "
                    f"{variable}."
                )
            elif background_img is None:
                st.info(
                    "Choose a brain template to show the coefficient overlay."
                )
            else:
                beta_img = cast("Nifti1Image", nib_load(str(beta_map)))
                logp_img = cast("Nifti1Image", nib_load(str(logp_map)))
                fig = dual_coded_viz(
                    beta_img=beta_img,
                    neg_log_p=logp_img,
                    bg_img=background_img,
                    p_thresh=0.01,
                    title=(
                        "Regression coefficient overlay with corrected "
                        f"p < 0.01 contours for {variable}"
                    ),
                )
                st.pyplot(fig, width=1300)
