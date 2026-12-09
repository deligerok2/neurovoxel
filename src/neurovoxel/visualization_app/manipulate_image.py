"""Render an interactive visualization of a selected NIfTI image."""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from nilearn.plotting import (  # pyright: ignore[reportMissingTypeStubs]
    view_img,  # pyright: ignore[reportUnknownVariableType, reportMissingTypeStubs]
)


def interactive_viz(images: dict[str, dict[str, Path]]) -> None:
    """Select one image for interactive visualization."""
    img_options: dict[str, Path] = {}
    for variable, maps_by_stat in images.items():
        for stat_name, map_path in maps_by_stat.items():
            name = f"{variable}: {stat_name}"
            img_options[name] = map_path

    if not img_options:
        st.info("No statistic maps are available to visualize.")
        st.session_state.selected_interactive_image = None
        return

    st.markdown(
        """
        <style>
        div[data-testid="stRadio"] div[role="radiogroup"] {
            justify-content: center;
        }
        </style>
        <h3 style="text-align: center;">Interactive Visualization</h3>
        """,
        unsafe_allow_html=True,
    )
    selected_option = st.radio(
        "Select a map to visualize",
        options=list(img_options),
        key="interactive_image_option",
        horizontal=True,
        label_visibility="collapsed",
        width="stretch",
    )
    st.session_state.selected_interactive_image = str(
        img_options[selected_option]
    )

    selected_path = st.session_state["selected_interactive_image"]
    view_options: dict[str, object] = {"title": selected_option}
    background_path = st.session_state.results.get("background_image")
    if background_path:
        view_options["bg_img"] = str(background_path)

    view = view_img(
        selected_path,
        **view_options,  # pyright: ignore[reportArgumentType]
    )
    iframe = view.get_iframe(  # pyright: ignore[reportUnknownMemberType]
        width=900,
        height=500,
    )
    components.html(
        (
            "<div style='width:100%; display:flex; "
            "justify-content:center; align-items:center;'>"
            f"{iframe}</div>"
        ),
        height=520,
        scrolling=False,
    )
