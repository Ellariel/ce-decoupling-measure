"""Small plotting helpers shared by the notebooks."""
import numpy as np


def label_points(ax, xs, ys, labels, fontsize=8, color="#222"):
    """Label scatter points without letting labels overlap each other or the points.

    For every point, candidate offsets are tried (right, left, above, below and the corners) and the first one whose text box does not
    overlap a previously placed label is used; if none is free, the one with the smallest overlap is used. Call after the axis limits
    are final (it draws the figure once to measure the text).
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    candidates = [(5, 3, "left", "bottom"), (5, -3, "left", "top"), (-5, 3, "right", "bottom"), (-5, -3, "right", "top"),
                  (0, 7, "center", "bottom"), (0, -7, "center", "top"), (9, 0, "left", "center"), (-9, 0, "right", "center")]
    placed = []

    def overlap(b1, b2):
        w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0); h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        return max(w, 0) * max(h, 0)

    # label crowded points first
    order = np.argsort([np.sum(np.hypot(*(pts - p).T) < 25) * -1 for p in pts])
    for i in order:
        best = None
        for dx, dy, ha, va in candidates:
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize, color=color)
            bb = t.get_window_extent(renderer)
            cost = sum(overlap(bb, b) for b in placed) + sum(overlap(bb, type(bb)([[q[0] - 3, q[1] - 3], [q[0] + 3, q[1] + 3]])) for j, q in enumerate(pts) if j != i)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, t, bb)
            else:
                t.remove()
            if cost == 0:
                break
        placed.append(best[2])
