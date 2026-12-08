"""Visualization page for the NeuroVoxel app."""

import re
from typing import TYPE_CHECKING, cast

import streamlit as st
from nibabel.loadsave import (
    load as nib_load,  # pyright: ignore[reportUnknownVariableType]
)

from neurovoxel.components.header import render_visualization_header
from neurovoxel.utils.viz import dual_coded_viz
from neurovoxel.visualization_app.input import (
    render_input,
)

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image


def visualization_app() -> None:
    """Run the NeuroVoxel visualization app."""
    st.set_page_config(page_title="NeuroVoxel Visualization", layout="wide")
    render_visualization_header()
    render_input()

    images_by_variable = st.session_state.results.get("images", {})
    selected_variables = st.session_state.results.get(
        "selected_variables",
        [],
    )
    if st.session_state.results.get("visualization_requested", False):
        background_path = st.session_state.results["background_image"]
        background_img = cast("Nifti1Image", nib_load(str(background_path)))
        figure_columns = st.columns(len(selected_variables))
        for variable, column in zip(
            selected_variables,
            figure_columns,
            strict=True,
        ):
            files = images_by_variable.get(variable, [])

            images_by_stat = {}
            for path in files:
                match = re.search(r"_stat-(.+?)_map\.nii(?:\.gz)?$", path.name)
                if match:
                    images_by_stat[match.group(1)] = cast(
                        "Nifti1Image",
                        nib_load(str(path)),
                    )

            beta_img: Nifti1Image = images_by_stat["beta"] # pyright: ignore[reportUnknownVariableType]
            neg_log_p_img: Nifti1Image = images_by_stat["logpmaxt"] # pyright: ignore[reportUnknownVariableType]
            t_img: Nifti1Image = images_by_stat["t"] # pyright: ignore[reportUnusedVariable, reportUnknownVariableType]  # noqa: F841

            fig = dual_coded_viz(
                beta_img=beta_img, # pyright: ignore[reportUnknownArgumentType]
                neg_log_p=neg_log_p_img, # pyright: ignore[reportUnknownArgumentType]
                bg_img=background_img,
                p_thresh=st.session_state.get("results", {}).get(
                    "p_thresh", 0.05
                ),
                title=f"Dual-coded visualization for {variable}",
            )
            with column:
                st.pyplot(fig, width="stretch")

    with st.expander("Session State"):
        st.write(st.session_state)

visualization_app()

