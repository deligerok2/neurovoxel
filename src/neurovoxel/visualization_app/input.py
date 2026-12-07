"""Input for the NeuroVoxel visualization app.

Input should be the results of a NeuroVoxel analysis.
"""

import re
from pathlib import Path

import streamlit as st


def render_input() -> bool:
    """Render the input for the NeuroVoxel visualization app."""
    results_box = st.empty()
    results_path = results_box.text_input(
        "Enter the path to the NeuroVoxel analysis results:",
        value=st.session_state.paths.get("OLS_results", ""),
        key="results_path",
    )

    # Update session state if the input changes
    if results_path:
        st.session_state["OLS_results"] = results_path
    else:
        st.session_state.pop("OLS_results", None)

    results_dir = Path(results_path) if results_path else None
    valid_input = results_dir is not None and results_dir.is_dir()
    images_dict = (
        parse_input(results_dir)
        if valid_input and results_dir is not None
        else {}
    )
    st.session_state.results["images"] = images_dict

    render_background_input(
        label="Enter the path to a brain background image (optional):",
    )

    render_color_map()

    select_images(valid_input, images_dict)

    p_thresh_input()

    return valid_input


def parse_input(results_dir: Path) -> dict[str, list[Path]]:
    """Parse the input for the NeuroVoxel visualization app."""
    if not results_dir.is_dir():
        msg = f"Input path is not a directory: {results_dir}"
        st.error(msg)
        raise ValueError(msg)

    subdirectories = [
        subdir for subdir in results_dir.iterdir() if subdir.is_dir()
    ]
    if not subdirectories:
        st.error("No tested-variable subdirectories found.")

    images_dict: dict[str, list[Path]] = {}
    for subdir in subdirectories:
        tested_variable = subdir.name
        for file in sorted(subdir.rglob("*")):
            if file.is_file() and file.name.endswith((".nii", ".nii.gz")):
                images_dict.setdefault(tested_variable, []).append(file)

    return images_dict

def select_images(
    valid_input: bool,
    images_by_variable: dict[str, list[Path]],
) -> list[str]:
    """Render one checkbox per NIfTI image and return selected paths."""
    previously_selected = set(
        st.session_state.results.get("selected_variables", [])
    )
    selected_vars: list[str] = []

    if valid_input and images_by_variable:
        st.subheader("Select predictor to visualize")
        for variable in images_by_variable:
            selected = st.checkbox(
                variable,
                value=variable in previously_selected,
                key=f"select_image_{variable}",
            )
            if selected:
                selected_vars.append(variable)

    st.session_state.results["selected_variables"] = selected_vars
    if valid_input and images_by_variable:
        st.caption(f"{len(selected_vars)} variable(s) selected")

    required_stats = {"beta", "t", "logpmaxt"}
    maps_are_complete = all(
        required_stats.issubset(
            _stat_names(images_by_variable.get(variable, []))
        )
        for variable in selected_vars
    )
    can_visualize = (
        valid_input
        and bool(selected_vars)
        and maps_are_complete
        and bool(st.session_state.results.get("background_image"))
    )
    st.session_state.results["visualization_requested"] = st.button(
        "Visualize images",
        key="visualize_images",
        disabled=not can_visualize,
    )

    return selected_vars


def _stat_names(image_paths: list[Path]) -> set[str]:
    """Return statistic identifiers parsed from map filenames."""
    names: set[str] = set()
    for image_path in image_paths:
        match = re.search(r"_stat-(.+?)_map\.nii(?:\.gz)?$", image_path.name)
        if match:
            names.add(match.group(1))
    return names

def render_background_input(
    label: str,
) -> bool:
    """Get background image path."""
    input_box = st.empty()
    inpt = input_box.text_input(
        label,
        value=st.session_state.paths.get("background", ""),
        key="background_input",
    )

    if inpt:
        st.session_state.paths["background"] = inpt

    valid_input = False
    if st.session_state.get("paths", {}).get("background"):
        input_path = Path(st.session_state.get("paths", {}).get("background"))
        if input_path.is_file():
            valid_input = True
            st.session_state.results["background_image"] = str(input_path)
        else:
            st.session_state.results.pop("background_image", None)
            st.error(f"File does not exist: {input_path}")
    else:
        st.session_state.results.pop("background_image", None)
        st.write("❗️ No brain background image selected.")

    return valid_input

def p_thresh_input() -> None:
    """Render p-value threshold input."""
    p_thresh = st.number_input(
        "Enter p-value threshold for visualization",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01,
        key="p_thresh_input",
    )
    st.session_state.results["p_thresh"] = p_thresh

def render_color_map() -> None:
    """Render color map selection."""
    st.subheader("Select color map for visualization")
    colormap = st.selectbox(
        "Choose a color map",
        options=[
            "viridis",
            "plasma",
            "inferno",
            "magma",
            "cividis",
            "Greys",
            "Purples",
            "Blues",
            "Greens",
            "Oranges",
            "Reds",
            "YlOrBr",
            "YlOrRd",
            "OrRd",
            "PuRd",
            "RdPu",
            "BuPu",
            "GnBu",
            "PuBu",
            "YlGnBu",
            "PuBuGn",
            "BuGn",
            "YlGn",
        ],
        index=0,
        key="colormap_selectbox"
    )
    st.session_state.results["colormap"] = colormap

def remove_zero_voxels() -> bool:
    """Render checkbox to remove zero voxels."""
    rm_vols_box = st.empty()
    rm_zero_voxels = rm_vols_box.checkbox(
            "Remove zero voxels from images",
            value=st.session_state.get("rm_zero_voxels", False),
            key="rm_zero_voxels_checkbox",
        )
    checkbox_status = False
    if rm_zero_voxels:
        checkbox_status = True
    st.session_state.results["rm_zero_voxels"] = checkbox_status
    return checkbox_status
