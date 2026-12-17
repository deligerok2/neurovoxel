"""Visualization page for the NeuroVoxel app."""

from io import BytesIO
from typing import TYPE_CHECKING, cast
from urllib.parse import quote
from zipfile import ZipFile

import streamlit as st
from matplotlib import pyplot as plt
from nibabel.loadsave import (
    load as nib_load,  # pyright: ignore[reportUnknownVariableType]
)

from neurovoxel.components.header import render_visualization_header
from neurovoxel.components.results_message import render_results_jump
from neurovoxel.utils.viz import dual_coded_viz
from neurovoxel.visualization_app.input import (
    render_input,
)

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image

MAX_DUAL_CODED_IMAGES_PER_ROW = 3
DUAL_CODED_IMAGE_WIDTH = 700


def visualization_app() -> None:
    """Run the NeuroVoxel visualization app."""
    st.set_page_config(page_title="NeuroVoxel Visualization", layout="wide")
    st.session_state.setdefault("paths", {})
    st.session_state.setdefault("results", {})
    render_visualization_header()
    render_input()

    images_by_variable = st.session_state.get("parsed_results", {})
    selected_variables = st.session_state.results.get(
        "selected_variables",
        [],
    )
    if st.session_state.results.get("visualization_requested", False):
        if not selected_variables:
            st.info("Select at least one predictor to visualize.")
            return

        background_path = st.session_state.results[
            "dual_coded_background_image"
        ]
        background_img = cast("Nifti1Image", nib_load(str(background_path)))
        rendered_images: dict[str, bytes] = {}
        for row_start in range(
            0,
            len(selected_variables),
            MAX_DUAL_CODED_IMAGES_PER_ROW,
        ):
            row_variables = selected_variables[
                row_start : row_start + MAX_DUAL_CODED_IMAGES_PER_ROW
            ]
            figure_columns = st.columns(MAX_DUAL_CODED_IMAGES_PER_ROW)[
                : len(row_variables)
            ]
            for variable, column in zip(
                row_variables,
                figure_columns,
                strict=True,
            ):
                stat_paths = images_by_variable.get(variable, {})
                beta_path = stat_paths.get("beta")
                logp_path = stat_paths.get("logpmaxt")
                if beta_path is None or logp_path is None:
                    st.warning(
                        f"Beta and logpmaxt maps are required for {variable}."
                    )
                    continue

                beta_img: Nifti1Image = cast(
                    "Nifti1Image",
                    nib_load(str(beta_path)),
                )
                neg_log_p_img: Nifti1Image = cast(
                    "Nifti1Image",
                    nib_load(str(logp_path)),
                )

                fig = dual_coded_viz(
                    beta_img=beta_img,  # pyright: ignore[reportUnknownArgumentType]
                    neg_log_p=neg_log_p_img,  # pyright: ignore[reportUnknownArgumentType]
                    bg_img=background_img,
                    p_thresh=st.session_state.get("results", {}).get(
                        "p_thresh", 0.05
                    ),
                    title=f"Dual-coded visualization for {variable}",
                    cmap = st.session_state.results["colormap"]
                )
                with BytesIO() as image_buffer:
                    try:
                        fig.savefig(  # pyright: ignore[reportUnknownMemberType]
                            image_buffer,
                            format="png",
                            dpi=200,
                            bbox_inches="tight",
                        )
                        image_data = image_buffer.getvalue()
                    finally:
                        plt.close(fig)

                with st.container(horizontal_alignment="center"):
                    column.image(image_data, width=DUAL_CODED_IMAGE_WIDTH)
                    filename = f"{quote(variable, safe=' ')}_dual_coded.png"
                    rendered_images[filename] = image_data

        if rendered_images:
            with BytesIO() as archive_buffer:
                with ZipFile(archive_buffer, mode="w") as archive:
                    for filename, image_data in rendered_images.items():
                        archive.writestr(filename, image_data)
                with st.container(
                    key="image-download", horizontal_alignment="center"
                ):
                    st.download_button(
                        "Download images",
                        data=archive_buffer.getvalue(),
                        file_name="dual_coded_images.zip",
                        mime="application/zip",
                        on_click="ignore",
                        width=300,
                    )
            render_results_jump(
                target_key="image-download", label="Download images"
            )

    with st.expander("Session State"):
        st.write(st.session_state)


if __name__ == "__main__":
    visualization_app()
