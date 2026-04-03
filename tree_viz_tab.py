import streamlit as st
import numpy as np
from decregrtree import Node


# ── tree traversal ────────────────────────────────────────────────────────────

def _subtree_size(node):
    if not isinstance(node, Node):
        return 1
    return 1 + _subtree_size(node.left_subtree) + _subtree_size(node.right_subtree)


def _clip_tree(node, max_depth, cur=0):
    """Limit tree to max_depth levels; replace deeper subtrees with mean leaf."""
    if not isinstance(node, Node):
        return node
    if cur >= max_depth:
        def _mean(n):
            if not isinstance(n, Node):
                return float(n)
            return (_mean(n.left_subtree) + _mean(n.right_subtree)) / 2
        return _mean(node)
    return Node(node.feature, node.threshold,
                _clip_tree(node.left_subtree,  max_depth, cur + 1),
                _clip_tree(node.right_subtree, max_depth, cur + 1))


def _collect_nodes(node, feature_names, depth=0, path=None,
                   parent_id=None, counter=None, records=None):
    """BFS-style collection of node metadata into a flat list."""
    if counter is None:  counter = [0]
    if records  is None: records  = []
    if path     is None: path     = []

    nid = counter[0]; counter[0] += 1

    if isinstance(node, Node):
        fname = feature_names[node.feature] if feature_names else f"F{node.feature}"
        records.append(dict(id=nid, depth=depth, parent=parent_id,
                            is_leaf=False, feature=fname,
                            threshold=node.threshold, path=list(path),
                            feature_idx=node.feature))
        _collect_nodes(node.left_subtree,  feature_names, depth + 1,
                       path + [f"{fname} <= {node.threshold:.4g}"],
                       nid, counter, records)
        _collect_nodes(node.right_subtree, feature_names, depth + 1,
                       path + [f"{fname} > {node.threshold:.4g}"],
                       nid, counter, records)
    else:
        records.append(dict(id=nid, depth=depth, parent=parent_id,
                            is_leaf=True, value=float(node), path=list(path),
                            feature_idx=None))
    return records


def _layout(records):
    """Assign x,y positions per-level."""
    from collections import defaultdict
    by_depth = defaultdict(list)
    for r in records:
        by_depth[r["depth"]].append(r["id"])

    slot = {}
    for depth in sorted(by_depth):
        for i, nid in enumerate(by_depth[depth]):
            slot[nid] = i

    x_gap, y_gap = 155, 110
    for r in records:
        depth = r["depth"]
        n = len(by_depth[depth])
        i = slot[r["id"]]
        r["x"] = (i - (n - 1) / 2) * x_gap
        r["y"] = depth * y_gap
    return records


# ── number formatter ──────────────────────────────────────────────────────────

def _fmt(v):
    """Human-readable number: 1.23M, 45.6k, 3.14, 0.00123"""
    av = abs(v)
    if av >= 1_000_000:  return f"{v/1_000_000:.2f}M"
    if av >= 1_000:      return f"{v/1_000:.1f}k"
    if av < 0.001 and av > 0: return f"{v:.3e}"
    return f"{v:.4g}"


# ── SVG builder ───────────────────────────────────────────────────────────────

def _build_svg(records, highlight_ids=None):
    highlight_ids = highlight_ids or set()
    id2r = {r["id"]: r for r in records}

    max_x = max(abs(r["x"]) for r in records) + 90
    max_y = max(r["y"] for r in records) + 80
    vw = max(720, int(max_x * 2) + 140)
    vh = int(max_y) + 70
    cx = vw // 2

    out = []
    out.append(
        f'<svg width="100%" viewBox="0 0 {vw} {vh}" '
        f'xmlns="http://www.w3.org/2000/svg" '
        f'style="font-family:ui-sans-serif,system-ui,sans-serif;background:#ffffff">'
    )
    out.append(
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        '<path d="M1 1L9 5L1 9" fill="none" stroke="#9ca3af" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"/></marker></defs>'
    )

    # edges
    for r in records:
        if r["parent"] is None:
            continue
        p  = id2r[r["parent"]]
        x1, y1 = cx + p["x"], p["y"] + 50
        x2, y2 = cx + r["x"], r["y"]
        on_path = r["id"] in highlight_ids and r["parent"] in highlight_ids
        stroke = "#f59e0b" if on_path else "#d1d5db"
        sw     = "2.5"     if on_path else "1.2"
        direction = "<=" if r["x"] <= p["x"] else ">"
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        out.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2+2}" '
            f'stroke="{stroke}" stroke-width="{sw}" marker-end="url(#arr)"/>'
        )
        out.append(
            f'<text x="{mx+6}" y="{my}" font-size="11" fill="#9ca3af">{direction}</text>'
        )

    # nodes
    for r in records:
        x, y = cx + r["x"], r["y"]
        on   = r["id"] in highlight_ids

        if r["is_leaf"]:
            fill   = "#fef3c7" if on else "#f0fdf4"
            stroke = "#f59e0b" if on else "#86efac"
            sw     = "2.2"     if on else "1"
            tc     = "#92400e" if on else "#166534"
            vstr   = _fmt(r["value"])
            out.append(
                f'<rect x="{x-56}" y="{y}" width="112" height="50" rx="9" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            out.append(
                f'<text x="{x}" y="{y+19}" text-anchor="middle" '
                f'font-size="11" fill="{tc}" font-weight="600">leaf</text>'
            )
            out.append(
                f'<text x="{x}" y="{y+38}" text-anchor="middle" '
                f'font-size="14" fill="{tc}" font-weight="700">y = {vstr}</text>'
            )
        else:
            fill   = "#fef3c7" if on else "#eff6ff"
            stroke = "#f59e0b" if on else "#93c5fd"
            sw     = "2.2"     if on else "1"
            nc     = "#78350f" if on else "#1e40af"
            tc2    = "#92400e" if on else "#2563eb"
            fname  = r["feature"]
            tstr   = _fmt(r["threshold"])
            # truncate long names smartly
            disp = fname if len(fname) <= 18 else fname[:16] + "…"
            out.append(
                f'<rect x="{x-66}" y="{y}" width="132" height="50" rx="9" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
            out.append(
                f'<text x="{x}" y="{y+19}" text-anchor="middle" '
                f'font-size="12" fill="{nc}" font-weight="700">{disp}</text>'
            )
            out.append(
                f'<text x="{x}" y="{y+38}" text-anchor="middle" '
                f'font-size="12" fill="{tc2}"><= {tstr}</text>'
            )

    out.append("</svg>")
    return "\n".join(out)


# ── path walker ───────────────────────────────────────────────────────────────

def _walk_path(clipped_tree, x_sample, records):
    """Return set of record ids on prediction path for x_sample."""
    path_ids = set()
    cur_node = clipped_tree
    cur_depth = 0

    while True:
        matched = None
        for r in records:
            if r["depth"] != cur_depth:
                continue
            if r["is_leaf"] and not isinstance(cur_node, Node):
                matched = r; break
            if (not r["is_leaf"] and isinstance(cur_node, Node)
                    and r["feature_idx"] == cur_node.feature
                    and abs(r["threshold"] - cur_node.threshold) < 1e-9):
                matched = r; break

        if matched is None:
            break
        path_ids.add(matched["id"])

        if not isinstance(cur_node, Node):
            break

        if x_sample[cur_node.feature] <= cur_node.threshold:
            cur_node = cur_node.left_subtree
        else:
            cur_node = cur_node.right_subtree
        cur_depth += 1

    return path_ids


# ── main tab ──────────────────────────────────────────────────────────────────

def show_tree_tab():
    st.markdown("### How a tree organizes data")
    st.markdown(
        "Each **blue node** represents a decision in the algorithm: which feature to use and what threshold to set. "
        "**Green Leaf** — prediction = the average `y` of all examples in this group. "
        "Enter the attribute values → you'll see the exact path of your sample highlighted in yellow."
    )

    if "model" not in st.session_state:
        st.info("First, train the model.")
        return

    model         = st.session_state.model
    feature_names = st.session_state.get("feature_names", None)
    target_name   = st.session_state.target_name
    n_trees       = len(model.trees)

    # controls
    col_a, col_b = st.columns(2)
    with col_a:
        tree_idx  = st.slider("Tree number", 0, n_trees - 1, 0,
                              help="Each tree was trained on a different bootstrap sample")
    with col_b:
        max_depth = st.slider("Display depth", 1, 6, 3,
                              help="More = more nodes, less readability")

    tree    = model.trees[tree_idx]
    clipped = _clip_tree(tree.tree, max_depth)
    records = _collect_nodes(clipped, feature_names)
    records = _layout(records)

    # sample input
    highlight_ids = set()
    prediction    = None

    with st.expander("🔍 Enter your sample — show the path in the tree"):
        if not feature_names:
            st.warning("The names of the attributes have not been saved.")
        else:
            st.caption("Enter the attribute values and press Enter—the path will be highlighted in yellow.")
            n_feats      = len(feature_names)
            cols_per_row = 4
            x_sample     = []

            for row_start in range(0, n_feats, cols_per_row):
                chunk = feature_names[row_start : row_start + cols_per_row]
                cols  = st.columns(len(chunk))
                for i, fname in enumerate(chunk):
                    fidx = row_start + i
                    with cols[i]:
                        # binary one-hot features
                        is_binary = any(kw in fname.lower() for kw in
                                        ["extracurr", "ocean", "prox_", "bev",
                                         "region_", "model_", "month_", "year_",
                                         "premium_"])
                        if is_binary:
                            v = st.selectbox(fname, [0.0, 1.0],
                                             key=f"fi_{fidx}",
                                             format_func=lambda v: "1 (Так)" if v else "0 (No)")
                        else:
                            v = st.number_input(fname, value=0.0,
                                                format="%.5g",
                                                key=f"fi_{fidx}")
                    x_sample.append(float(v))

            if len(x_sample) == n_feats:
                highlight_ids = _walk_path(clipped, x_sample, records)
                # follow path to leaf
                cur = clipped
                while isinstance(cur, Node):
                    cur = (cur.left_subtree if x_sample[cur.feature] <= cur.threshold
                           else cur.right_subtree)
                prediction = float(cur)
                st.success(
                    f"Tree #{tree_idx} provides for: "
                    f"**{target_name} = {prediction:,.2f}**"
                )

    # SVG
    svg = _build_svg(records, highlight_ids)
    svg_height = max(r["y"] for r in records) + 140
    st.components.v1.html(
        f'<div style="overflow-x:auto;border-radius:10px;'
        f'border:1px solid #e5e7eb;padding:14px;background:#fff">{svg}</div>',
        height=svg_height,
        scrolling=True
    )

    # splits table
    st.markdown("#### Specific branches of this tree")
    splits = [r for r in records if not r["is_leaf"]]
    if splits:
        import pandas as pd
        rows = []
        for r in sorted(splits, key=lambda x: (x["depth"], x["id"])):
            rows.append({
                "Depth":       r["depth"],
                "Feature":        r["feature"],
                "Threshold":         _fmt(r["threshold"]),
                "Path to the node": " → ".join(r["path"]) if r["path"] else "root",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # explanation
    with st.expander("📖 How to Read a Tree"):
        st.markdown(f"""
**How is the threshold selected at the node??**
The algorithm iterates through all possible features and thresholds and selects the one
that minimizes the **weighted MSE**:

`MSE_weighted = (n_left × MSE_left + n_right × MSE_right) / n_total`

**Leaf** = the average `{target_name}` of all training examples included here.

**Why do different trees have different classifications?**
Tree #{tree_idx} was trained on its bootstrap sample (~63% unique rows).
Toggle “Tree Number” to see completely different features and thresholds.

**Yellow Route** — a specific route (fill out the form above).
        """)