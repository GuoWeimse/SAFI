"""Save pipeline figures as plain-named PNGs, MATLAB style.

No SVG anywhere (D-032 for the pipeline, D-056 for Step 6B). Step 6B's
regional images are PNGs that carry their render fingerprint, so a resume can
tell its own image from a stale or foreign one (save_images_only). Beside
every PNG goes the same figure as a zoomable ``<name>.pyzw`` (D-055,
safi_live_figure).
"""
from __future__ import annotations

import os
import re
import tempfile
import uuid
import warnings

import matplotlib
from matplotlib import font_manager
from matplotlib.text import Text
from PIL import Image


_ARTIFACT_FINGERPRINT = re.compile(r"[0-9a-f]{64}\Z")


font_manager.findfont("Arial", fallback_to_default=False)
matplotlib.rcParams.update({"font.family": "Arial"})


def apply_arial(fig):
    """Keep saved and editable figure text in the same font."""
    for item in fig.findobj(match=Text):
        item.set_fontfamily("Arial")


def _temp_path(folder, suffix):
    fd, temporary = tempfile.mkstemp(
        prefix=f".safi_figure_{os.getpid()}_{uuid.uuid4().hex}_",
        suffix=suffix, dir=folder)
    os.close(fd)
    return temporary


def _save_png(fig, path, dpi):
    """Atomic PNG write. MATLAB-style reruns overwrite the same plain name;
    a Windows file lock (figure open in the GUI viewer) keeps the old file.
    Returns whether the PNG on disk is now this figure."""
    folder = os.path.dirname(path)
    temporary = _temp_path(folder, ".png")
    try:
        fig.savefig(temporary, dpi=dpi, metadata={"Software": "SAFI"})
        try:
            os.replace(temporary, path)
            return True
        except PermissionError:
            warnings.warn(f"PNG 被占用，保留旧图: {path}", RuntimeWarning)
            return False
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _remember(fig, png_path, dpi):
    """The zoomable copy beside the PNG, ``<name>.pyzw`` (D-055).

    Only once the PNG on disk is this figure, so the two always match; a
    figure that cannot be kept warns and stays a PNG (safi_live_figure).
    """
    import safi_live_figure
    return safi_live_figure.remember(fig, png_path, dpi)


def image_is_complete(path, expected_fingerprint=None):
    """Whether a SAFI PNG is readable, whole, and carries a render fingerprint
    -- the given one, when one is given. Anything but a PNG is not."""
    if (expected_fingerprint is not None
            and not _ARTIFACT_FINGERPRINT.fullmatch(str(expected_fingerprint))):
        return False
    if os.path.splitext(path)[1].lower() != ".png":
        return False
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                return False
            fingerprint = image.info.get("SAFI-Fingerprint")
            image.verify()
        return (_ARTIFACT_FINGERPRINT.fullmatch(str(fingerprint or "")) is not None
                and (expected_fingerprint is None
                     or fingerprint == expected_fingerprint))
    except (OSError, SyntaxError, ValueError):
        return False


def image_fingerprint(path):
    """The render fingerprint a SAFI PNG declares, or None.

    Read from the PNG's text chunk, which precedes the pixels: a PNG whose
    pixels are damaged still says whose it is, so Step 6B repairs its own
    image in place instead of taking it for someone else's (D-056).
    """
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                return None
            value = image.info.get("SAFI-Fingerprint")
    except (OSError, SyntaxError, ValueError):
        return None
    return value if _ARTIFACT_FINGERPRINT.fullmatch(str(value or "")) else None


def save_images_only(fig, png_path, *, artifact_fingerprint, dpi=120):
    """Save a Step 6B image: a PNG carrying its render fingerprint, left as it
    is when the PNG on disk already is that image. Returns ``{"png": path}``.

    Until D-056 a signed SVG went beside it for editable labels; the operator
    wants no SVG at all (2026-11-05).
    """
    if not _ARTIFACT_FINGERPRINT.fullmatch(str(artifact_fingerprint)):
        raise ValueError("图像产物指纹必须是 64 位小写 SHA-256")
    apply_arial(fig)
    base, _ = os.path.splitext(os.path.abspath(png_path))
    os.makedirs(os.path.dirname(base), exist_ok=True)
    path = base + ".png"
    if not image_is_complete(path, artifact_fingerprint):
        temporary = _temp_path(os.path.dirname(base), ".png")
        try:
            fig.savefig(temporary, dpi=dpi, metadata={
                "Software": "SAFI", "SAFI-Fingerprint": artifact_fingerprint})
            os.replace(temporary, path)
            _remember(fig, path, dpi)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return {"png": path}


def save_figure(fig, png_path, dpi=120, matlab_data=False):
    """Save one figure as a plain-named PNG (MATLAB-style overwrite).

    No SVG beside it any more (2026-10-17, operator's request): 2c's scatter
    panels hold up to 1.5 M points, so its SVGs ran to 450 MB and took most
    of 2c's time. The editable copy is the MATLAB rebuild below.

    With ``matlab_data`` an additional ``<base>_matlab_data.mat`` lands
    beside it, carrying every plotted series' coordinates and text, plus
    ``<base>_matlab_rebuild.m`` -- running that script in MATLAB redraws the
    figure with native handles and can ``saveas`` a real ``.fig``. A MAT
    file cannot be synthesised into the modern ``.fig`` container from
    Python (the text payload lives in MCOS objects scipy cannot write), so
    the rebuild script is the bridge; it is deterministic and needs no
    toolboxes.
    """
    apply_arial(fig)
    base, _ = os.path.splitext(os.path.abspath(png_path))
    folder = os.path.dirname(base)
    os.makedirs(folder, exist_ok=True)
    paths = {"png": base + ".png"}
    replaced = _save_png(fig, paths["png"], dpi)
    if matlab_data:
        try:
            paths["matlab_data"] = _write_matlab_data(fig, base)
        except Exception as exc:                 # noqa: BLE001
            warnings.warn(f"MATLAB 数据包写出失败: {exc}", RuntimeWarning)
    if replaced:
        _remember(fig, paths["png"], dpi)
    return paths


def _matlab_text(string):
    r"""A matplotlib string as MATLAB should draw it, with its interpreter.

    Mathtext such as ``$\sigma_\mathrm{x}$`` becomes TeX ``\sigma_x`` under
    'tex'; a string without ``$`` keeps 'none', so "sigma_x (nm)" does not
    grow a subscript.
    """
    string = str(string)
    if "$" not in string:
        return string, "none"
    return re.sub(r"\\mathrm\{([^}]*)\}", r"\1", string).replace("$", ""), "tex"


def _rgb(color):
    """Any matplotlib colour spec (name, 'C0', '#hex', RGBA) -> [r, g, b]."""
    from matplotlib import colors as mcolors
    try:
        return [float(v) for v in mcolors.to_rgb(color)]
    except (ValueError, TypeError):
        return [0.0, 0.0, 0.0]


def _cmap_table(mappable):
    """The mappable's colormap as a 256x3 RGB table MATLAB applies directly.

    MATLAB has no viridis or inferno built in. Substituting parula or hot
    would change what an intensity map says; the exact table does not.
    """
    import numpy as np
    return np.asarray(mappable.get_cmap()(np.linspace(0.0, 1.0, 256)))[:, :3]


# matplotlib marker/line-style codes -> MATLAB's; anything else draws none
_MATLAB_MARKERS = {".": ".", "o": "o", "x": "x", "+": "+", "*": "*",
                   "s": "s", "D": "d", "d": "d", "^": "^", "v": "v",
                   ">": ">", "<": "<", "p": "p", "h": "h"}
_MATLAB_STYLES = {"-": "-", "--": "--", "-.": "-.", ":": ":"}


def _write_matlab_data(fig, base):
    """Export a figure's layout and plotted content, for a native MATLAB rebuild.

    Everything the rebuild needs to reproduce the figure rather than an empty
    frame: each axes at its own position (a 3x3 panel stays 3x3), its limits,
    direction, aspect, title and axis labels; and every kind of artist the
    SAFI figures use --

    * histograms (``ax.hist`` bars, Rectangle patches) as bin edges + counts,
      which MATLAB's ``histogram`` redraws natively;
    * 2-D histograms (``hist2d``/``pcolormesh``, a QuadMesh) as the count grid
      and its edges;
    * images (``imshow``) with their extent, so an nm-scaled map keeps its nm
      axes;
    * scatters, lines, and text.

    Colour maps travel as RGB tables and colour limits as numbers. Colorbar
    axes are not exported as axes: the parent is flagged and MATLAB draws its
    own ``colorbar``.

    Before this, a figure with a QuadMesh raised on ``get_sizes`` (so Fig.1 and
    Fig.3 never got a package), histogram bars were not exported at all, and
    the titles that were exported were never drawn -- the rebuilt Fig.4 was an
    empty axes.
    """
    import numpy as np
    import scipy.io as sio
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.patches import Rectangle

    import safi_console  # noqa: F401  GBK console bootstrap

    parents_with_colorbar = set()
    plot_axes = []
    for ax in fig.axes:
        colorbar = getattr(ax, "_colorbar", None)
        if colorbar is not None:
            parent = getattr(getattr(colorbar, "mappable", None), "axes", None)
            if parent is not None:
                parents_with_colorbar.add(id(parent))
            continue
        plot_axes.append(ax)

    payload, keys, kinds = {}, [], []

    def add(kind, prefix, fields):
        key = f"{prefix}s{len(keys)}"
        for name, value in fields.items():
            payload[f"{key}_{name}"] = value
        keys.append(key)
        kinds.append(kind)

    def filled(values):
        return np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)

    for number, ax in enumerate(plot_axes):
        prefix = f"a{number}_"
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        aspect = ax.get_aspect()
        payload[prefix + "pos"] = np.asarray(ax.get_position().bounds, float)
        # The box the axes occupies *with* its title, labels and tick labels.
        # tight_layout has already made these non-overlapping, so handing them
        # to MATLAB as OuterPosition lets MATLAB fit its own, differently
        # sized text inside each box. Using the plot-area position alone left
        # MATLAB's taller titles and lower x labels colliding across rows.
        try:
            renderer = fig.canvas.get_renderer()
            outer = ax.get_tightbbox(renderer).transformed(
                fig.transFigure.inverted()).bounds
            payload[prefix + "outer"] = np.asarray(outer, float)
        except Exception:                         # noqa: BLE001
            payload[prefix + "outer"] = payload[prefix + "pos"]
        payload[prefix + "xlim"] = np.asarray(sorted((x0, x1)), float)
        payload[prefix + "ylim"] = np.asarray(sorted((y0, y1)), float)
        payload[prefix + "xrev"] = float(x0 > x1)
        payload[prefix + "yrev"] = float(y0 > y1)
        payload[prefix + "equal"] = float(
            isinstance(aspect, (int, float)) and float(aspect) == 1.0)
        for name, string in (("title", ax.get_title()),
                             ("xlabel", ax.get_xlabel()),
                             ("ylabel", ax.get_ylabel())):
            payload[prefix + name], payload[prefix + name + "_interp"] = (
                _matlab_text(string))
        # point sizes, which only mean the same thing on both sides because
        # the figure is also exported in inches (fig_w_in / fig_h_in)
        ticks = ax.get_xticklabels()
        payload[prefix + "title_fs"] = float(ax.title.get_fontsize())
        payload[prefix + "label_fs"] = float(ax.xaxis.label.get_fontsize())
        payload[prefix + "tick_fs"] = float(ticks[0].get_fontsize()
                                             if ticks else 10.0)
        payload[prefix + "colorbar"] = float(id(ax) in parents_with_colorbar)
        payload[prefix + "legend"] = float(ax.get_legend() is not None)

        for image in ax.images:
            array = image.get_array()
            if array is None:
                continue
            data = filled(array)
            left, right, bottom, top = image.get_extent()
            fields = {"data": data,
                      "extent": np.asarray([left, right, bottom, top], float)}
            if data.ndim == 2:
                fields.update(cmap=_cmap_table(image),
                              clim=np.asarray(image.get_clim(), float))
                add("image", prefix, fields)
            else:
                add("rgb", prefix, fields)

        for collection in ax.collections:
            if isinstance(collection, QuadMesh):
                coords = np.asarray(collection.get_coordinates(), float)
                xe, ye = coords[0, :, 0], coords[:, 0, 1]
                grid = filled(collection.get_array()).reshape(
                    len(ye) - 1, len(xe) - 1)
                add("mesh", prefix, {
                    "c": grid, "xe": xe, "ye": ye,
                    "cmap": _cmap_table(collection),
                    "clim": np.asarray(collection.get_clim(), float)})
            elif isinstance(collection, PathCollection):
                offsets = np.asarray(collection.get_offsets(), float)
                if not len(offsets):
                    continue
                sizes = collection.get_sizes()
                faces = collection.get_facecolors()
                add("scatter", prefix, {
                    "x": offsets[:, 0], "y": offsets[:, 1],
                    "size": float(sizes[0]) if len(sizes) else 6.0,
                    "color": (np.asarray(faces[0][:3], float) if len(faces)
                              else np.asarray([0.0, 0.0, 1.0]))})

        bars = sorted((p for p in ax.patches
                       if isinstance(p, Rectangle) and p.get_width() > 0),
                      key=lambda p: p.get_x())
        if bars:
            left = np.asarray([p.get_x() for p in bars], float)
            width = np.asarray([p.get_width() for p in bars], float)
            height = np.asarray([p.get_height() for p in bars], float)
            color = np.asarray(_rgb(bars[0].get_facecolor()), float)
            # edge colour (none when invisible), face alpha and line width,
            # so black-edged or translucent bars rebuild as they were drawn
            edge = bars[0].get_edgecolor()
            style = {"edge": (np.asarray(edge[:3], float)
                              if edge[3] > 0 and bars[0].get_linewidth() > 0
                              else np.zeros(0)),
                     "alpha": float(bars[0].get_facecolor()[3]),
                     "lw": float(bars[0].get_linewidth())}
            tolerance = 1e-9 * max(1.0, float(np.abs(width).max()))
            if np.allclose(left[1:], (left + width)[:-1], rtol=0,
                           atol=tolerance):
                add("hist", prefix, {
                    "edges": np.append(left, left[-1] + width[-1]),
                    "counts": height, "color": color, **style})
            else:
                centres = left + width / 2.0
                spacing = (float(np.median(np.diff(centres)))
                           if len(centres) > 1 else float(width[0]))
                add("bar", prefix, {"x": centres, "height": height,
                                    "color": color,
                                    "bwidth": float(width[0]) / spacing,
                                    **style})

        # a histogram drawn as one step area (Fig.1 panel 3, ~67 000 bins)
        # carries the bar style MATLAB should rebuild it with
        for area in ax.patches:
            style = getattr(area, "matlab_hist", None)
            if style is None or not hasattr(area, "get_data"):
                continue
            values, edges = area.get_data()[:2]
            add("hist", prefix, {
                "edges": np.asarray(edges, float),
                "counts": np.asarray(values, float),
                "color": np.asarray(style["color"], float),
                "edge": np.asarray(style["edge"], float),
                "alpha": float(style["alpha"]), "lw": float(style["lw"])})

        for line in ax.lines:
            try:
                x = np.asarray(line.get_xdata(), float)
                y = np.asarray(line.get_ydata(), float)
            except (TypeError, ValueError):
                continue
            if not len(x):
                continue
            label = str(line.get_label() or "")
            add("line", prefix, {
                "x": x, "y": y, "color": np.asarray(_rgb(line.get_color())),
                "width": float(line.get_linewidth()),
                "marker": _MATLAB_MARKERS.get(str(line.get_marker()), "none"),
                # MATLAB's own MarkerSize when the plot recorded it: for '.'
                # the two programs size the dot differently (step3_events.
                # _matlab_dots), so matplotlib's ms would draw it too small
                "msize": float(getattr(line, "matlab_markersize",
                                       line.get_markersize())),
                "style": _MATLAB_STYLES.get(str(line.get_linestyle()), "none"),
                "label": "" if label.startswith("_") else label})

        for text in ax.texts:
            string = text.get_text()
            if not string:
                continue
            tx, ty = text.get_position()
            string, interp = _matlab_text(string)
            add("text", prefix, {
                "x": float(tx), "y": float(ty), "str": string,
                "interp": interp,
                "units": ("normalized" if text.get_transform() == ax.transAxes
                          else "data")})

    # Inches, not pixels: font sizes are in points on both sides, so the
    # text-to-axes proportions only survive if the figure is the same physical
    # size. Sized in pixels, MATLAB's screen DPI rescaled the text against the
    # exported axes positions and the supertitle landed on panel 2's title.
    width_in, height_in = fig.get_size_inches()
    supertitle = getattr(fig, "_suptitle", None)
    payload["fig_w_in"] = float(width_in)
    payload["fig_color"] = np.asarray(_rgb(fig.get_facecolor()), float)
    payload["fig_h_in"] = float(height_in)
    payload["suptitle"] = supertitle.get_text() if supertitle is not None else ""
    payload["suptitle_y"] = float(supertitle.get_position()[1]
                                  if supertitle is not None else 0.98)
    payload["suptitle_fs"] = float(supertitle.get_fontsize()
                                   if supertitle is not None else 12.0)
    payload["n_axes"] = float(len(plot_axes))
    payload["series_keys"] = np.array(keys, dtype=object)
    payload["series_kinds"] = np.array(kinds, dtype=object)

    data_path = base + "_matlab_data.mat"
    sio.savemat(data_path, payload, format="5")

    script_path = base + "_matlab_rebuild.m"
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(_REBUILD_SCRIPT_TEMPLATE.format(
            mat=os.path.basename(data_path)))
    return data_path


def rebuild_figs_with_matlab(script_paths, timeout=300):
    """Run the local MATLAB once to rebuild every figure as a real .fig.

    The rebuild logic is inlined into a generated driver (a temporary
    function file), so figure/data filenames can be any length -- MATLAB
    refuses to ``run`` a script whose name exceeds its 63-character limit,
    which the overlay figures' mask-hash names blow straight past. Returns
    the list of ``.fig`` paths that now exist; a machine without MATLAB on
    PATH, or whose launch fails/licence errors, degrades to ``[]`` with a
    RuntimeWarning (the data packages remain the fallback).
    """
    import shutil
    import subprocess
    import tempfile

    import safi_console  # noqa: F401  GBK console bootstrap

    pairs = []           # (data_path, fig_path)
    for s in script_paths:
        s = str(s)
        data = s.replace("_matlab_rebuild.m", "_matlab_data.mat")
        if os.path.isfile(data):
            pairs.append((data, s.replace("_matlab_rebuild.m", ".fig")))
    if not pairs:
        return []
    matlab = shutil.which("matlab")
    if matlab is None:
        warnings.warn("PATH 上找不到 matlab.exe，跳过 .fig 自动重建"
                      "（数据包已写出，可在 MATLAB 中手动调用"
                      " safi_rebuild_fig）", RuntimeWarning)
        return []

    def q(path):
        return os.path.abspath(path).replace("\\", "/").replace("'", "''")

    # One try/catch per figure. Without it the first figure MATLAB could not
    # rebuild raised out of the driver and every figure after it in the batch
    # silently got no .fig at all.
    body = ["function safi_batch_rebuild()"]
    for data, fig in pairs:
        body.append(f"try, safi_rebuild_fig('{q(data)}', '{q(fig)}'); "
                    f"catch err, fprintf('SAFI_FIG_FAIL|%s|%s\\n', "
                    f"'{q(fig)}', err.message); end")
    body.append("end")
    tmpdir = tempfile.mkdtemp(prefix="safi_fig_rebuild_")
    driver = os.path.join(tmpdir, "safi_batch_rebuild.m")
    helper = os.path.join(tmpdir, "safi_rebuild_fig.m")
    with open(driver, "w", encoding="utf-8") as fh:
        fh.write("\n".join(body) + "\n")
    with open(helper, "w", encoding="utf-8") as fh:
        fh.write(_REBUILD_FUNCTION_BODY)
    try:
        result = subprocess.run(
            [matlab, "-batch",
             "run('" + driver.replace("\\", "/") + "'); exit;"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout)
        # MATLAB's own error text used to be captured and thrown away, so a
        # figure that failed left no trace beyond a missing .fig
        for line in (result.stdout or "").splitlines():
            if line.startswith("SAFI_FIG_FAIL|"):
                _tag, name, message = (line.split("|", 2) + ["", ""])[:3]
                warnings.warn(f"MATLAB 重建失败: {os.path.basename(name)}"
                              f" — {message}", RuntimeWarning)
        if result.returncode != 0 and result.stderr:
            warnings.warn("MATLAB 批处理异常退出: "
                          + result.stderr.strip().splitlines()[-1],
                          RuntimeWarning)
    except (subprocess.TimeoutExpired, OSError) as exc:
        warnings.warn(f"MATLAB 批量重建未完成: {exc}", RuntimeWarning)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return [fig for _data, fig in pairs if os.path.isfile(fig)]


_REBUILD_FUNCTION_BODY = r'''function safi_rebuild_fig(dataPath, figFile)
% Rebuild one SAFI figure with native MATLAB handles: layout, data, labels.
S = load(dataPath);
% inches, so point-sized text keeps its proportion to the axes
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', ...
    'Position', [0.5 0.5 double(S.fig_w_in) double(S.fig_h_in)]);
if isfield(S, 'fig_color'), fig.Color = double(S.fig_color); end
keys = S.series_keys; kinds = S.series_kinds;
if ~iscell(keys), keys = {}; kinds = {}; end
for k = 0:double(S.n_axes)-1
    p = sprintf('a%d_', k);
    % each axes at its own place: a 3x3 panel stays 3x3 rather than becoming
    % one long row of subplots. OuterPosition is matplotlib's box including
    % title and labels, so MATLAB fits its own text inside it.
    ax = axes(fig, 'Units', 'normalized', ...
        'OuterPosition', double(S.([p 'outer'])));
    hold(ax, 'on'); box(ax, 'on');
    for s = 1:numel(keys)
        key = keys{s};
        if ~startsWith(key, p), continue; end
        f = @(name) S.([key '_' name]);
        switch kinds{s}
            case 'line'
                h = plot(ax, double(f('x')), double(f('y')));
                h.Color = double(f('color'));
                h.LineWidth = double(f('width'));
                h.LineStyle = char(f('style'));
                h.Marker = char(f('marker'));
                h.MarkerSize = max(double(f('msize')), 1);
                label = char(f('label'));
                if isempty(label)
                    h.HandleVisibility = 'off';
                else
                    h.DisplayName = label;
                end
            case 'scatter'
                h = scatter(ax, double(f('x')), double(f('y')), ...
                    max(double(f('size')), 1), double(f('color')), 'filled');
                h.HandleVisibility = 'off';
            case 'hist'
                h = histogram(ax, 'BinEdges', double(f('edges')), ...
                    'BinCounts', double(f('counts')), ...
                    'FaceColor', double(f('color')), 'EdgeColor', 'none', ...
                    'FaceAlpha', 1);
                bar_style(h, S, key);
                h.HandleVisibility = 'off';
            case 'bar'
                w = 1;
                if isfield(S, [key '_bwidth']), w = double(f('bwidth')); end
                h = bar(ax, double(f('x')), double(f('height')), w, ...
                    'FaceColor', double(f('color')), 'EdgeColor', 'none');
                bar_style(h, S, key);
                h.HandleVisibility = 'off';
            case 'mesh'
                xe = double(f('xe')); ye = double(f('ye'));
                xc = (xe(1:end-1) + xe(2:end)) / 2;
                yc = (ye(1:end-1) + ye(2:end)) / 2;
                imagesc(ax, xc([1 end]), yc([1 end]), double(f('c')));
                colormap(ax, double(f('cmap')));
                c = double(f('clim'));
                % a uniform image (e.g. a flat mask.tif) has equal limits,
                % which MATLAB rejects; leave its automatic CLim then
                if c(2) > c(1), set(ax, 'CLim', c); end
            case 'image'
                d = double(f('data')); e = double(f('extent'));  % [l r b t]
                [nr, nc] = size(d);
                dx = (e(2) - e(1)) / nc; dy = (e(3) - e(4)) / nr;
                imagesc(ax, [e(1) + dx/2, e(2) - dx/2], ...
                    [e(4) + dy/2, e(3) - dy/2], d);
                colormap(ax, double(f('cmap')));
                c = double(f('clim'));
                % a uniform image (e.g. a flat mask.tif) has equal limits,
                % which MATLAB rejects; leave its automatic CLim then
                if c(2) > c(1), set(ax, 'CLim', c); end
            case 'rgb'
                d = double(f('data')); e = double(f('extent'));
                if max(d(:)) > 1, d = d / 255; end
                [nr, nc, ~] = size(d);
                dx = (e(2) - e(1)) / nc; dy = (e(3) - e(4)) / nr;
                image(ax, [e(1) + dx/2, e(2) - dx/2], ...
                    [e(4) + dy/2, e(3) - dy/2], d(:, :, 1:3));
            case 'text'
                if strcmp(char(f('units')), 'normalized')
                    text(ax, double(f('x')), double(f('y')), char(f('str')), ...
                        'Units', 'normalized', 'Interpreter', interp_of(S, key));
                else
                    text(ax, double(f('x')), double(f('y')), char(f('str')), ...
                        'Interpreter', interp_of(S, key));
                end
        end
    end
    set(ax, 'XLim', double(S.([p 'xlim'])), 'YLim', double(S.([p 'ylim'])));
    if double(S.([p 'yrev'])), set(ax, 'YDir', 'reverse');
    else, set(ax, 'YDir', 'normal'); end
    if double(S.([p 'xrev'])), set(ax, 'XDir', 'reverse'); end
    if double(S.([p 'equal'])), daspect(ax, [1 1 1]); end
    % Interpreter none: "sigma_x (nm)" must not turn the x into a subscript
    set(ax, 'FontSize', double(S.([p 'tick_fs'])));
    title(ax, char(S.([p 'title'])), ...
        'Interpreter', interp_of(S, [p 'title']), ...
        'FontSize', double(S.([p 'title_fs'])), 'FontWeight', 'normal');
    xlabel(ax, char(S.([p 'xlabel'])), ...
        'Interpreter', interp_of(S, [p 'xlabel']), ...
        'FontSize', double(S.([p 'label_fs'])));
    ylabel(ax, char(S.([p 'ylabel'])), ...
        'Interpreter', interp_of(S, [p 'ylabel']), ...
        'FontSize', double(S.([p 'label_fs'])));
    if double(S.([p 'colorbar'])), colorbar(ax); end
    if double(S.([p 'legend'])), legend(ax, 'show', 'Interpreter', 'none'); end
    hold(ax, 'off');
end
% The supertitle goes where matplotlib put it. sgtitle picks its own height
% and does not move manually positioned axes, so it sat on panel 2's title.
supertitle = char(S.suptitle);
if ~isempty(supertitle)
    y = double(S.suptitle_y);
    annotation(fig, 'textbox', [0, y - 0.02, 1, 0.04], ...
        'String', supertitle, 'Interpreter', 'none', 'EdgeColor', 'none', ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontSize', double(S.suptitle_fs));
end
% A .fig stores the figure's Visible state. Rendered hidden for the batch, it
% would also *open* hidden, so a double-click shows nothing. CreateFcn runs
% when the file is loaded and makes the window visible there.
set(fig, 'CreateFcn', 'set(gcbo,''Visible'',''on'')');
savefig(fig, figFile);
close(fig);
end

function v = interp_of(S, name)
% 'tex' where the Python side drew mathtext, otherwise 'none'
v = 'none';
if isfield(S, [name '_interp']), v = char(S.([name '_interp'])); end
end

function bar_style(h, S, key)
% edge colour, face alpha and line width, when the data file carries them
if isfield(S, [key '_edge']) && ~isempty(S.([key '_edge']))
    h.EdgeColor = double(S.([key '_edge']));
end
if isfield(S, [key '_alpha']), h.FaceAlpha = double(S.([key '_alpha'])); end
if isfield(S, [key '_lw']) && double(S.([key '_lw'])) > 0
    h.LineWidth = double(S.([key '_lw']));
end
end
'''


_REBUILD_SCRIPT_TEMPLATE = """%% Rebuild this SAFI figure with native MATLAB handles.
%% 1c rebuilds automatically; this file documents the manual fallback.
%% Inside MATLAB:
%%   addpath('<safi code folder>')
%%   safi_rebuild_fig('<data>/<name>_matlab_data.mat', ...
%%                    '<data>/<name>.fig')
%% The rebuild function body lives in safi_figures.py
%% (_REBUILD_FUNCTION_BODY) and is generated beside every automatic batch.
dataPath = fullfile(fileparts(mfilename('fullpath')), {mat!r});
figFile = [dataPath(1:end-17) '.fig'];   % strip '_matlab_data.mat'
fprintf('数据包就绪: %s\n', dataPath);
fprintf('重建目标: %s\n', figFile);
"""
