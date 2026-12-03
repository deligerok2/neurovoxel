"""Visualization page for the NeuroVoxel app."""

import streamlit as st

from neurovoxel.components.header import render_visualization_header
from neurovoxel.visualization_app.input import remove_zero_voxels, render_input
from neurovoxel.visualization_app.manipulate_image import manipulate_image


def visualization_app() -> None:
    """Run the NeuroVoxel visualization app."""
    st.set_page_config(page_title="NeuroVoxel Visualization", layout="wide")
    render_visualization_header()
    render_input()
    remove_zero_voxels()

    for image in st.session_state.results.get("selected_images", []):
        fig = manipulate_image(
            image,
            title=image,
            color_map=st.session_state.results.get("colormap", "gray"),
            background_image=st.session_state.results.get("background_image"),
            rm_zero_voxels=st.session_state.results.get(
                "rm_zero_voxels", False
            )
        )
        st.pyplot(fig)

    switch_page = st.button("Return to Analysis Page")
    if switch_page:
        st.switch_page("app.py")

    with st.expander("Session State"):
        st.write(st.session_state)

visualization_app()