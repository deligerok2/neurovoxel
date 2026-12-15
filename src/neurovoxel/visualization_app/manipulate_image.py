"""Render an interactive visualization of a selected NIfTI image."""

from json import dumps
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from nilearn.plotting import (  # pyright: ignore[reportMissingTypeStubs]
    view_img,  # pyright: ignore[reportUnknownVariableType, reportMissingTypeStubs]
)
from streamlit.components.v2 import component

_map_picker = component(  # pyright: ignore[reportUnknownVariableType]
    "interactive_map_picker",
    html=(
        '<h4 class="picker-heading">Select map to image:</h4>'
        '<div class="variables" role="group" aria-label="Tested variables">'
        "</div>"
    ),
    css="""
        .picker-heading {
            font-size: .875rem;
            font-weight: normal;
            margin: 0 0 .25rem;
            text-align: center;
        }
        .variables {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: .5rem;
        }
        .variable { position: relative; min-width: 0; }
        button {
            font: inherit;
            color: var(--st-text-color);
            background: var(--st-background-color);
            border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
            border-radius: .5rem;
            padding: .35rem .75rem;
            cursor: pointer;
            overflow-wrap: anywhere;
        }
        button:hover, button:focus-visible, button.selected,
        button[aria-pressed="true"] {
            color: var(--st-primary-color);
            border-color: currentColor;
        }
        .maps {
            position: absolute;
            z-index: 10;
            top: 100%;
            left: 0;
            min-width: max-content;
            padding: .25rem;
            background: var(--st-background-color);
            border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
            border-radius: .5rem;
            box-shadow: 0 .25rem .75rem #0002;
        }
        .maps button { display: block; width: 100%; text-align: start; }
        .maps button + button { margin-top: .25rem; }
    """,
    js="""
        export default function ({ data, parentElement, setStateValue }) {
            const variables = parentElement.querySelector('.variables');
            variables.replaceChildren();

            for (const [index, [variable, stats]] of data.variables.entries()) {
                const group = document.createElement('div');
                group.className = 'variable';
                const trigger = document.createElement('button');
                trigger.type = 'button';
                trigger.textContent = `${variable} ▾`;
                trigger.setAttribute('aria-label', variable);
                const isSelected = ([, id]) => id === data.selected;
                trigger.classList.toggle('selected', stats.some(isSelected));

                const maps = document.createElement('div');
                maps.className = 'maps';
                maps.id = `maps-${index}`;
                maps.setAttribute('role', 'group');
                maps.setAttribute('aria-label', `${variable} statistical maps`);
                trigger.setAttribute('aria-controls', maps.id);

                const setOpen = (open) => {
                    maps.hidden = !open;
                    trigger.setAttribute('aria-expanded', String(open));
                };
                setOpen(false);
                group.addEventListener('pointerenter', (event) => {
                    if (event.pointerType === 'mouse') setOpen(true);
                });
                group.addEventListener('pointerleave', (event) => {
                    if (event.pointerType === 'mouse') setOpen(false);
                });
                group.addEventListener('focusout', (event) => {
                    if (!group.contains(event.relatedTarget)) setOpen(false);
                });
                group.addEventListener('keydown', (event) => {
                    if (event.key === 'Escape' && !maps.hidden) {
                        trigger.focus();
                        setOpen(false);
                        event.stopPropagation();
                    }
                });
                trigger.addEventListener('click', (event) => {
                    setOpen(event.pointerType === 'mouse' || maps.hidden);
                });

                for (const choice of stats) {
                    const [stat, id] = choice;
                    const option = document.createElement('button');
                    option.type = 'button';
                    option.textContent = stat;
                    const pressed = String(isSelected(choice));
                    option.setAttribute('aria-pressed', pressed);
                    option.addEventListener('click', () => {
                        trigger.focus();
                        setOpen(false);
                        setStateValue('selected', id);
                    });
                    maps.append(option);
                }
                group.append(trigger, maps);
                variables.append(group);
            }
        }
    """,
)


def interactive_viz(images: dict[str, dict[str, Path]]) -> None:
    """Select one image for interactive visualization."""
    variables: list[tuple[str, list[tuple[str, str]]]] = []
    img_options: dict[str, tuple[str, Path]] = {}
    for variable, maps_by_stat in images.items():
        if maps_by_stat:
            options: list[tuple[str, str]] = []
            for stat, path in maps_by_stat.items():
                option_id = dumps([variable, stat])
                options.append((stat, option_id))
                img_options[option_id] = (f"{variable}: {stat}", path)
            variables.append((variable, options))

    if not img_options:
        st.info("No statistic maps are available to visualize.")
        st.session_state.selected_interactive_image = None
        return

    picker_state = st.session_state.get("interactive_map_picker", {})
    selected = picker_state.get("selected")
    if selected not in img_options:
        selected = next(iter(img_options))
    _map_picker(
        key="interactive_map_picker",
        data={"variables": variables, "selected": selected},
        on_selected_change=lambda: None,
    )

    title, path = img_options[selected]
    selected_path = str(path)
    st.session_state.selected_interactive_image = selected_path
    view_options: dict[str, object] = {"title": title, "opacity": 0.5}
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
        height=400,
        scrolling=False,
    )
