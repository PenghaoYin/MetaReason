import io
import json
import threading

import matplotlib
from PIL import Image

from prompt.img2meta import img2meta_prompt

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

_PLOT_LOCK = threading.Lock()


class _GeometryDrawer:
    def __init__(self, meta_data, min_size=512, max_size=1024, draw_points=True):
        self.meta_data = meta_data
        self.min_size = min_size
        self.max_size = max_size
        self.points = meta_data.get("points", {})
        self.shapes = meta_data.get("shapes", [])
        self.linewidth = max(min_size / 256, 1)
        self.fontsize = self.min_size / 16
        self.fontname = self._get_fontname()
        self.draw_points = draw_points
        self.fig, self.ax = None, None
        self._calculate_bounds()

    def _get_fontname(self):
        """Return the closest available Times-compatible serif font."""
        preferred_fonts = ["Times New Roman", "Nimbus Roman", "STIX", "P052"]
        available_fonts = set(f.name for f in font_manager.fontManager.ttflist)

        for font in preferred_fonts:
            if font in available_fonts:
                return font

        return "serif"

    def _calculate_bounds(self):
        if not self.points:
            self.min_x = self.min_y = 0
            self.max_x = self.max_y = 10
        else:
            x_vals = [p[0] for p in self.points.values()]
            y_vals = [p[1] for p in self.points.values()]
            self.min_x, self.max_x = min(x_vals), max(x_vals)
            self.min_y, self.max_y = min(y_vals), max(y_vals)

            for shape in self.shapes:
                if shape.get("type") == "circle":
                    center = shape.get("center")
                    radius = shape.get("radius", 1)
                    if center in self.points:
                        cx, cy = self.points[center]
                        self.min_x = min(self.min_x, cx - radius)
                        self.max_x = max(self.max_x, cx + radius)
                        self.min_y = min(self.min_y, cy - radius)
                        self.max_y = max(self.max_y, cy + radius)

        self.width = self.max_x - self.min_x
        self.height = self.max_y - self.min_y
        self.margin = max(self.width, self.height) * 0.1 or 1
        self.x_range = self.width + 2 * self.margin
        self.y_range = self.height + 2 * self.margin

    def _init_figure(self):
        aspect_ratio = self.x_range / self.y_range
        if self.x_range <= self.y_range:
            fig_width = self.min_size / 100
            fig_height = fig_width / aspect_ratio
        else:
            fig_height = self.min_size / 100
            fig_width = fig_height * aspect_ratio

        if self.max_size is not None and self.max_size > 0:
            if fig_width * 100 > self.max_size:
                fig_width = self.max_size / 100
            if fig_height * 100 > self.max_size:
                fig_height = self.max_size / 100

        self.fig, self.ax = plt.subplots(figsize=(fig_width, fig_height), dpi=100)
        self.ax.set_xlim(self.min_x - self.margin, self.max_x + self.margin)
        self.ax.set_ylim(self.min_y - self.margin, self.max_y + self.margin)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def _draw_segment(self, shape, linestyle):
        p1, p2 = shape.get("points", [])
        if p1 in self.points and p2 in self.points:
            x1, y1 = self.points[p1]
            x2, y2 = self.points[p2]
            self.ax.plot(
                [x1, x2], [y1, y2], linestyle=linestyle, color="black", linewidth=self.linewidth
            )

    def _draw_line(self, shape, linestyle):
        p1, p2 = shape.get("points", [])
        if p1 in self.points and p2 in self.points:
            x1, y1 = self.points[p1]
            x2, y2 = self.points[p2]
            dx, dy = x2 - x1, y2 - y1
            boundary_points = []

            if abs(dx) > 1e-9:
                for x in self.ax.get_xlim():
                    y = y1 + (x - x1) * dy / dx
                    if self.ax.get_ylim()[0] <= y <= self.ax.get_ylim()[1]:
                        boundary_points.append((x, y))

            if abs(dy) > 1e-9:
                for y in self.ax.get_ylim():
                    x = x1 + (y - y1) * dx / dy
                    if self.ax.get_xlim()[0] <= x <= self.ax.get_xlim()[1]:
                        boundary_points.append((x, y))

            if len(boundary_points) >= 2:
                p1, p2 = boundary_points[:2]
                self.ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    linestyle=linestyle,
                    color="black",
                    linewidth=self.linewidth,
                )

    def _draw_circle(self, shape, linestyle):
        center = shape.get("center")
        radius = shape.get("radius", 1)
        if center in self.points:
            cx, cy = self.points[center]
            circle = patches.Circle(
                (cx, cy),
                radius,
                fill=False,
                edgecolor="black",
                linestyle=linestyle,
                linewidth=self.linewidth,
            )
            self.ax.add_patch(circle)

    def _draw_shapes(self):
        style_map = {"solid": "-", "dashed": "--"}
        for shape in self.shapes:
            shape_type = shape.get("type")
            style = shape.get("style", "solid")
            linestyle = style_map.get(style, "-")

            if shape_type == "segment":
                self._draw_segment(shape, linestyle)
            elif shape_type == "line":
                self._draw_line(shape, linestyle)
            elif shape_type == "circle":
                self._draw_circle(shape, linestyle)

    def _draw_points(self):
        for name, (x, y) in self.points.items():
            if name != "":
                self.ax.scatter(x, y, s=20, c="black", zorder=5)

                self.ax.annotate(
                    name,
                    (x, y),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=self.fontsize,
                    fontname=self.fontname,
                )
            else:
                pass

    def _draw(self):
        with _PLOT_LOCK:
            try:
                self._init_figure()
                self._draw_shapes()
                if self.draw_points:
                    self._draw_points()
                plt.tight_layout()

                buf = io.BytesIO()
                self.fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
                buf.seek(0)
                pil_image = Image.open(buf).convert("RGB")
                return pil_image
            finally:
                if self.fig:
                    plt.close(self.fig)


def draw_geometry(
    meta_data, min_size=512, max_size=1024, draw_points=True, return_none_with_error=True
):
    """Render geometry metadata as a PIL image."""
    try:
        drawer = _GeometryDrawer(
            meta_data, min_size=min_size, max_size=max_size, draw_points=draw_points
        )
        return drawer._draw()
    except Exception as e:
        if not return_none_with_error:
            raise e
        else:
            return None


class Geometry:
    """Manage mutable geometry metadata and drawing operations."""

    def __init__(self, question_images=None, img2meta_model=None, meta_data=None):

        self.question_images = [] if question_images is None else question_images
        self.img2meta_model = img2meta_model
        self.meta_data = meta_data
        self.LEN_DIR = None

    # ------------------------

    # ------------------------
    def _get_len_dir(self):
        xs = [coord[0] for coord in self.meta_data["points"].values()]
        ys = [coord[1] for coord in self.meta_data["points"].values()]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        return min(width, height) / 4

    def _get_coord(self, p: str):
        """Return the coordinates of point ``p``."""
        return self.meta_data["points"][p]

    def _add_point(self, coord, name: str):
        """Register a named point in the geometry metadata."""
        self.meta_data["points"][name] = coord
        return name

    def _line_intersection(self, A, B, C, D):
        """Return the unique intersection of infinite lines AB and CD."""
        ax, ay = self._get_coord(A)
        bx, by = self._get_coord(B)
        cx, cy = self._get_coord(C)
        dx, dy = self._get_coord(D)

        denom = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx)
        if abs(denom) < 1e-9:
            raise ValueError("Lines are parallel or coincident, no unique intersection point.")

        t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / denom
        return ax + t * (bx - ax), ay + t * (by - ay)

    def _in_segment(self, Pxy, A, B):
        """Return whether a coordinate lies on segment AB."""
        px, py = Pxy
        ax, ay = self._get_coord(A)
        bx, by = self._get_coord(B)

        if abs((px - ax) * (by - ay) - (py - ay) * (bx - ax)) > 1e-9:
            return False
        return (px - ax) * (px - bx) + (py - ay) * (py - by) <= 1e-9

    # ------------------------

    # ------------------------
    def _parse_json(self, text):
        try:
            return json.loads(text.split("```json")[-1].split("```")[0])
        except Exception:
            raise ValueError("Error in parsing meta information.") from None

    def convert_question_image_to_meta(self, description: str):
        """Convert the question image to metadata and render its reconstruction."""

        content = [{"type": "text", "text": img2meta_prompt}]
        for image in self.question_images:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": description})

        try:
            response = self.img2meta_model.generate(content)
            question_image_meta = self._parse_json(response)
            self.meta_data = question_image_meta
            self.LEN_DIR = self._get_len_dir() if self.meta_data else None
            return self.draw_geometry() if self.meta_data else None
        except Exception as e:
            print("Error in converting question image to meta:", e)
            self.meta_data = None
            self.LEN_DIR = None
            return None

    # ------------------------

    # ------------------------
    def connect_points(self, linear: tuple):
        """Append a line or segment between two existing points."""
        linear_type, point1, point2 = linear
        if linear_type not in ("line", "segment"):
            raise ValueError(f"Unsupported linear type: {linear_type}")
        if point1 not in self.meta_data["points"]:
            raise KeyError(f"Point {point1} not found in meta_data.")
        if point2 not in self.meta_data["points"]:
            raise KeyError(f"Point {point2} not found in meta_data.")
        self.meta_data["shapes"].append(
            {"type": linear_type, "points": [point1, point2], "style": "dashed"}
        )

    # ------------------------

    # ------------------------

    def draw_intersection_point(self, linear1: tuple, linear2: tuple, name: str):
        if name in self.meta_data["points"]:
            raise ValueError(
                f"Point name '{name}' already exists in meta_data. Please choose a different name."
            )

        t1, A1, B1 = linear1
        t2, A2, B2 = linear2
        P = self._line_intersection(A1, B1, A2, B2)
        ok1 = (t1 == "line") or (t1 == "segment" and self._in_segment(P, A1, B1))
        ok2 = (t2 == "line") or (t2 == "segment" and self._in_segment(P, A2, B2))
        if not (ok1 and ok2):
            raise ValueError(
                f"No intersection found for linear elements {linear1!r} and {linear2!r}."
            )
        self._add_point([P[0], P[1]], name=name)

    def draw_segment(self, point1: str, point2: str):
        self.connect_points(("segment", point1, point2))

    def draw_perpendicular_to_linear(self, point: str, linear: tuple, name: str):
        """Draw a perpendicular from ``point`` and name its foot."""
        if name in self.meta_data["points"]:
            raise ValueError(
                f"Point name '{name}' already exists in meta_data. Please choose a different name."
            )

        t, A, B = linear
        px, py = self._get_coord(point)
        ax, ay = self._get_coord(A)
        bx, by = self._get_coord(B)
        dx, dy = bx - ax, by - ay
        if dx == 0 and dy == 0:
            raise ValueError("The target linear element degenerates to a point.")

        apx, apy = px - ax, py - ay

        L2 = dx * dx + dy * dy
        t0 = (apx * dx + apy * dy) / L2

        hx = ax + t0 * dx
        hy = ay + t0 * dy

        H = self._add_point([hx, hy], name=name)

        self.connect_points(("segment", point, H))

    def draw_geometry(self):
        """Render the current geometry as a PIL image."""
        return draw_geometry(self.meta_data)
