"""Input for the NeuroVoxel visualization app.

Input should be the results of a NeuroVoxel analysis.
"""

from pathlib import Path

import streamlit as st


def render_input() -> bool:
    """Render the input for the NeuroVoxel visualization app."""
    results_box = st.empty()
    results_path = results_box.text_input(
        "Enter the path to the NeuroVoxel analysis results:",
        value=st.session_state.paths.get("OLS_images", ""),
        key="results_path",
    )

    # Update session state if the input changes
    if results_path:
        st.session_state.results["OLS_images"] = results_path
    else:
        st.session_state.results.pop("OLS_images", None)

    valid_input = False
    image_files: list[Path] = []
    if st.session_state.get("results", {}).get("OLS_images"):
        image_path = Path(
            st.session_state.get("results", {}).get("OLS_images")
        )
        if image_path.is_dir():
            valid_input = True
            image_files = sorted(
                (
                    path
                    for path in image_path.iterdir()
                    if path.is_file()
                    and path.name.lower().endswith((".nii", ".nii.gz"))
                ),
                key=lambda path: path.name.casefold(),
            )
        else:
            st.error(f"Directory does not exist: {image_path}")
    else:
        st.write("❗️ No image directory selected.")

    render_background_input(
        label="Enter the path to a brain background image (optional):",
    )

    render_color_map()

    if valid_input:
        if image_files:
            select_images(valid_input=True, files=image_files)
        else:
            st.info(
                "No NIfTI images (.nii or .nii.gz) found in this directory."
            )
            st.session_state.results["selected_images"] = []
    else:
        st.session_state.results["selected_images"] = []

    return valid_input


def select_images(valid_input: bool, files: list[Path]) -> list[Path]:
    """Render one checkbox per NIfTI image and return selected paths."""
    if not valid_input:
        return []

    st.subheader("Select neuroimages to visualize")
    previously_selected = set(
        st.session_state.results.get("selected_images", [])
    )
    selected_files: list[Path] = []

    for image_file in files:
        image_id = str(image_file.resolve())
        selected = st.checkbox(
            image_file.name,
            value=image_id in previously_selected,
            key=f"select_image_{image_id}",
        )
        if selected:
            selected_files.append(image_file)

    st.session_state.results["selected_images"] = [
        str(image_file.resolve()) for image_file in selected_files
    ]
    st.caption(f"{len(selected_files)} image(s) selected")

    if selected_files and st.button("Visualize images", key="visualize_images"):
        st.session_state.results["visualization_requested"] = True

    return selected_files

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