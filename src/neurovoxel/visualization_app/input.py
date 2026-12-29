"""Input for the NeuroVoxel visualization app.

Input should be the results of a NeuroVoxel analysis.
"""

from pathlib import Path

import streamlit as st

from neurovoxel.utils.viz import P_OPTIONS, STAT_OPTIONS
from neurovoxel.visualization_app.manipulate_image import interactive_viz


def render_input() -> bool:
    """Render the input for the NeuroVoxel visualization app."""
    st.subheader(
        "Input for NeuroVoxel Analysis Results", text_alignment="center"
    )

    results = st.session_state.results
    transferred_dir = st.session_state.pop("visualization_transfer_dir", None)
    default_path = st.session_state.get(
        "OLS_results", st.session_state.paths.get("OLS_results", "")
    )
    if transferred_dir is not None:
        st.session_state["results_path"] = str(transferred_dir)
        results.pop("active_results_dir", None)

    with st.container(horizontal=True, horizontal_alignment="center"):
        results_path = st.text_input(
            "NeuroVoxel output folder or its Main_OLS_Results folder",
            value=default_path if transferred_dir is None else None,
            key="results_path",
            width=1500,
        )

    results_dir = Path(results_path) if results_path else None
    try:
        valid_input = results_dir is not None and results_dir.is_dir()
    except OSError:
        valid_input = False

    with st.container(horizontal=True, horizontal_alignment="center"):
        load_results = st.button(
            "Visualize results",
            key="visualize_results_button",
            disabled=not valid_input,
        )

    if results_dir is None:
        st.error("Enter a path to the results directory.")
    elif not valid_input:
        st.error(f"The results path is not a directory: {results_path}")

    # Update session state if the input changes
    if results_path:
        st.session_state["OLS_results"] = results_path
    else:
        st.session_state.pop("OLS_results", None)

    if (
        results_dir is None
        or not valid_input
        or (
            not load_results
            and results.get("active_results_dir") != results_dir
        )
    ):
        results.pop("active_results_dir", None)
        results["visualization_requested"] = False
        st.session_state.parsed_results = {}
        return valid_input

    if load_results:
        maps_dir = results_dir / "Main_OLS_Results"
        st.session_state.parsed_results = parse_input(
            maps_dir if maps_dir.is_dir() else results_dir
        )
        results["active_results_dir"] = results_dir
    images_dict = st.session_state.parsed_results

    st.space("small")

    st.html("""
        <style>
        .st-key-module_1,
        .st-key-module_2 {
            background-color: #eeeeee;
        }
        </style>
        """)

    # Module 1: Interactive Visualization
    with st.container(horizontal=True, horizontal_alignment="center"):  # noqa: SIM117
        with st.container(
            key="module_1",
            border=True,
            width=1600,
            height=680,
            horizontal_alignment="center",
        ):
            st.subheader(
                "Interactive Visualization Module", text_alignment="center"
            )
            render_background_input(
                label="Enter the path to a brain background image (optional):",
            )
            interactive_viz(images_dict)

    st.space("small")

    # Module 2: generating color maps
    with st.container(horizontal=True, horizontal_alignment="center"):  # noqa: SIM117
        with st.container(
            key="module_2",
            border=True,
            width=1600,
            height=700,
            horizontal_alignment="center",
        ):
            st.subheader(
                "Dual-coded Map Generation Module", text_alignment="center"
            )
            render_color_map()
            p_thresh_input()
            render_background_input(
                label="Enter the path to a brain background image (required):",
                optional=False,
                background_key="dual_coded_background",
            )
            select_images(valid_input, images_dict)

    return valid_input


def parse_input(results_dir: Path) -> dict[str, dict[str, Path]]:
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

    known_stats = {stat.replace("_", "") for stat in STAT_OPTIONS + P_OPTIONS}
    images_dict: dict[str, dict[str, Path]] = {}
    for subdir in subdirectories:
        subdict: dict[str, Path] = {}
        for file in sorted(subdir.rglob("*")):
            if file.is_file() and file.name.endswith((".nii", ".nii.gz")):
                stem = file.name.removesuffix(".gz").removesuffix(".nii")
                stat = stem.rpartition("stat-")[2].removesuffix("_map")
                if stat in known_stats:
                    subdict[stat] = file
        if subdict:
            images_dict[subdir.name] = subdict

    return images_dict


def select_images(
    valid_input: bool,
    images_by_variable: dict[str, dict[str, Path]],
) -> list[str]:
    """Render one checkbox per NIfTI image and return selected paths."""
    previously_selected = set(
        st.session_state.results.get("selected_variables", [])
    )
    selected_vars: list[str] = []

    if valid_input and images_by_variable:
        st.html(
            '<div style="font-size: 0.875rem;">'
            "Select predictor to visualize</div>",
            width=1500,
        )
        for variable in images_by_variable:
            selected = st.checkbox(
                variable,
                value=variable in previously_selected,
                key=f"select_image_{variable}",
                width=1500,
            )
            if selected:
                selected_vars.append(variable)

    st.session_state.results["selected_variables"] = selected_vars
    if valid_input and images_by_variable:
        st.caption(
            f"{len(selected_vars)} variable(s) selected",
            width=1500,
        )

    required_stats = {"beta", "t", "logpmaxt"}
    maps_are_complete = all(
        required_stats.issubset(images_by_variable.get(variable, {}).keys())
        for variable in selected_vars
    )
    can_visualize = (
        valid_input
        and bool(selected_vars)
        and maps_are_complete
        and bool(st.session_state.results.get("dual_coded_background_image"))
    )

    with st.container(horizontal_alignment="center"):
        st.session_state.results["visualization_requested"] = st.button(
            "Visualize images",
            key="visualize_images",
            disabled=not can_visualize,
        )

    return selected_vars


def render_background_input(
    label: str,
    optional: bool = True,
    *,
    background_key: str = "background",
) -> bool:
    """Get the background image path, defaulting to the saved template."""
    import json  # noqa: PLC0415

    paths = st.session_state.paths
    results = st.session_state.results
    image_key = f"{background_key}_image"
    template = ""
    if (results_dir := results.get("active_results_dir")) is not None:
        try:
            parameters_file = results_dir / "parameters.json"
            parameters = json.loads(parameters_file.read_text(encoding="utf-8"))
            saved_template: object = parameters["paths"]["template"]
            if isinstance(saved_template, str) and saved_template.strip():
                relative_path = results_dir / saved_template
                template = (
                    str(relative_path)
                    if relative_path.is_file()
                    else saved_template
                )
        except (KeyError, OSError, TypeError, ValueError):
            pass

    with st.container(horizontal=True, horizontal_alignment="center"):
        input_box = st.empty()
        inpt = input_box.text_input(
            label,
            value=paths.get(background_key, template),
            key=f"{background_key}_input",
            width=1500,
        )

    if inpt and inpt != template:
        paths[background_key] = inpt
    else:
        paths.pop(background_key, None)

    if inpt:
        input_path = Path(inpt)
        if input_path.is_file():
            results[image_key] = str(input_path)
            return True
        st.error(f"File does not exist: {input_path}")
    elif not optional:
        st.write("❗️ No brain background image selected.")

    results.pop(image_key, None)
    return False


def p_thresh_input() -> None:
    """Render p-value threshold input."""
    p_thresh = st.slider(
        "Enter p-value threshold for contours",
        min_value=0.0,
        max_value=0.2,
        value=0.05,
        step=0.01,
        key="p_thresh_input",
        width=1500,
    )
    st.session_state.results["p_thresh"] = p_thresh


def render_color_map() -> None:
    """Render color map selection."""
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
        key="colormap_selectbox",
        width=1500,
    )
    st.session_state.results["colormap"] = colormap
