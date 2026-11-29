"""Shared Plotly styling used by every project: title, fonts, margins, legend and colors."""

INK = "#1f1f1d"
MUTED = "#6b6a66"
GRID = "#e6e5e0"
OUTLIER_COLOR = "#c4314b"
FONT_FAMILY = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"


def to_json(fig):
    return fig.to_json()


def layout(fig, title, x_title=None, y_title=None, height=440, subtitle=None, legend_rows=1, has_x_title=True):
    """Common styling. The legend sits below the x-axis title, sized by its number of rows."""
    text = f"<b>{title}</b>"
    if subtitle:
        text += f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>"
    top = 86 if subtitle else 64
    gap = 66 if (has_x_title or x_title) else 34
    bottom = gap + 22 * legend_rows + 14
    plot_height = max(height - top - bottom, 120)
    fig.update_layout(
        title={"text": text, "x": 0, "xanchor": "left", "y": 0.97, "yanchor": "top", "font": {"size": 16}},
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": 13, "color": INK},
        separators=",.",
        height=height,
        margin={"l": 70, "r": 24, "t": top, "b": bottom},
        hoverlabel={"font": {"size": 12, "family": FONT_FAMILY}},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        showlegend=True,
    )
    fig.update_layout(
        legend={
            "orientation": "h", "yanchor": "top", "y": -gap / plot_height,
            "xanchor": "left", "x": 0, "font": {"size": 12},
        }
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#c9c8c2")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#c9c8c2")
    return fig


def rgba(hex_color, alpha):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
