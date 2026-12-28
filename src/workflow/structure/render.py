"""Run pymol -cq render.py in a selected structure directory."""
import itertools
import json
import math
from pathlib import Path

from pymol import cmd
from pymol.cgo import CYLINDER

WIDTH, HEIGHT = 2000, 1500
ASPECT = WIDTH / HEIGHT


def load_chain(scene):
    cmd.load(scene["file"], "source_model")
    atoms = cmd.get_model("source_model and polymer.protein", state=1).atom
    target = [a.index for a in atoms if a.chain == scene["chain"]]
    if not target:
        raise ValueError("Selected chain is missing")
    cmd.select_list("target", "source_model", target, mode="index")
    cmd.create("protein_model", "target", 1, 1)
    cmd.delete("target")
    cmd.delete("source_model")
    # Use the same alternate location as the coordinate reader.
    ca = {}
    for a in cmd.get_model("protein_model and name CA").atom:
        if a.q <= 0 or not all(map(math.isfinite, a.coord)):
            continue
        old = ca.get(a.resi)
        if old is None or (-a.q, a.alt) < (-old.q, old.alt):
            ca[a.resi] = a
    if not ca:
        raise ValueError("Selected chain has no C-alpha coordinates")
    return ca


def focus_region(chain, markers, cutoff):
    # Trim only contiguous terminal runs for the overviews. A marked site
    # extends the interval even if its own confidence is below the threshold.
    keep = [i for i, a in enumerate(chain) if a.b >= cutoff or a.index in markers]
    if not keep or keep[-1] - keep[0] < 2:
        return chain
    return chain[keep[0]:keep[-1] + 1]


def project(atoms, view):
    # PyMOL's view rotation is stored in column-major order.
    a, b, c, d, e, f, g, h, i = view[:9]
    return [(x*a + y*d + z*g, x*b + y*e + z*h, x*c + y*f + z*i)
            for x, y, z in (atom.coord for atom in atoms)]


def visibility(points, radii):
    # Approximate occlusion with projected C-alpha positions, not a surface
    # accessibility calculation. Only nearby points can overlap a marker.
    cell_size = 2 * max(radii.values())
    cells = {}
    for i, (x, y, _) in enumerate(points):
        cells.setdefault((x // cell_size, y // cell_size), []).append(i)
    clear = [set(), set()]
    for i, radius in radii.items():
        x, y, z = points[i]
        col, row = x // cell_size, y // cell_size
        visible = [True, True]
        for u in (col - 1, col, col + 1):
            for v in (row - 1, row, row + 1):
                for j in cells.get((u, v), ()):
                    if i == j:
                        continue
                    px, py, pz = points[j]
                    d2 = (px - x)**2 + (py - y)**2
                    if j in radii and d2 < (radius + radii[j])**2:
                        visible = [False, False]
                    elif d2 < radius**2:
                        visible[int(pz < z)] = False
        for face in (0, 1):
            if visible[face]:
                clear[face].add(i)
    return clear


def choose_views(atoms, markers, priority):
    cmd.select_list("overview_ca", "protein_model", [a.index for a in atoms], mode="index")
    cmd.disable("overview_ca")
    if len(atoms) >= 3:
        cmd.orient("overview_ca", state=1, animate=0)
    base = cmd.get_view()
    radii = {i: markers[a.index] for i, a in enumerate(atoms) if a.index in markers}
    if len(radii) != len(markers) or not radii:
        raise ValueError("All marked sites must be in the displayed interval")
    key = {i for i in radii if atoms[i].index in priority}
    best = None
    for tilt in (0, 15, -15, 30, -30):
        for angle in range(0, 180, 10):
            cmd.set_view(base)
            cmd.turn("x", angle)
            cmd.turn("y", tilt)
            view = cmd.get_view()
            xyz = project(atoms, view)
            # Both signs of each line of sight. Prefer a set of three views
            # covering different residues, then the clearest first panel.
            axes = [visibility(pts, radii) for pts in (
                xyz, [(-z, y, x) for x, y, z in xyz], [(x, -z, y) for x, y, z in xyz])]
            for sides in itertools.product((0, 1), repeat=3):
                sets = [axis[s] for axis, s in zip(axes, sides)]
                union = set.union(*sets)
                score = (len(union & key), len(union), len(sets[0] & key),
                         len(sets[0]), sum(map(len, sets)))
                if best is None or score > best:
                    best, chosen, signs = score, view, sides
    for name, axis, turn, flip in zip(("front", "side", "top"), "yyx",
                                       (0, -90, 90), signs):
        cmd.set_view(chosen)
        cmd.turn(axis, turn + 180 * flip)
        yield name, cmd.get_view()



def frame(atoms, rotation):
    # Orthographic fit to the projected bounds, including marker/ribbon
    # clearance and a margin on the tighter axis. Do not change the model.
    view = list(rotation)
    bounds = [(min(v), max(v)) for v in zip(*project(atoms, view))]
    mid = [(lo + hi) / 2 for lo, hi in bounds]
    dx, dy, dz = [(hi - lo) / 2 + 3 for lo, hi in bounds]
    half_height = 1.08 * max(dx / ASPECT, dy)
    distance = max(half_height / math.tan(math.radians(10)), dz + 4)
    view[9:12] = [0, 0, -distance]
    view[12:15] = [sum(view[3*i+j] * mid[j] for j in range(3)) for i in range(3)]
    view[15:17] = [distance - dz - 3, distance + dz + 3]
    cmd.set_view(view)


def annotate(name, atoms, markers, labels):
    """Use separate, hideable objects. Never add atoms to the protein."""
    view = cmd.get_view()
    half = -view[11] * math.tan(math.radians(10))
    unit = 2 * half / HEIGHT
    oz = -view[11] - view[15] - 1
    def world(x, y):
        return [view[12+i] + x * view[3*i] + y * view[3*i+1] + oz * view[3*i+2]
                for i in range(3)]
    xy = [(x, y) for x, y, _ in project(atoms, view)]
    cx, cy = [(min(v) + max(v))/2 for v in zip(*xy)]
    points = {a.index: (x-cx, y-cy) for a, (x, y) in zip(atoms, xy)}
    used, lines, placed = [], [], []
    for idx, text in labels.items():
        x, y = points[idx]
        # Candidate rectangles in concentric rings, excluding the margins,
        # other labels and markers. Prefer short leaders over crowded areas.
        w, h = (17 * len(text) + 17) * unit, 41 * unit
        best = None
        for r in (0.06, 0.13, 0.22, 0.34, 0.48, 0.65):
            for k in range(16):
                dx, dy = math.cos(k*math.pi/8), math.sin(k*math.pi/8)
                edge = min(w/max(abs(dx), 1e-9), h/max(abs(dy), 1e-9))
                d = markers[idx] + edge + r*half
                u, v = x + d*dx, y + d*dy
                if abs(u) + w > half*ASPECT*.98 or abs(v) + h > half*.98:
                    continue
                if any(abs(u-a)<w+aw and abs(v-b)<h+ah for a,b,aw,ah in used):
                    continue
                if any(abs(u-a)<w+markers[j] and abs(v-b)<h+markers[j]
                       for j,(a,b) in points.items() if j in markers):
                    continue
                # Keep another site's marker out of this leader line.
                if any(0 < (a-x)*dx + (b-y)*dy < d and
                       abs((a-x)*dy - (b-y)*dx) < markers[j] + 4*unit
                       for j in markers if j != idx for a,b in [points[j]]):
                    continue
                count = sum(abs(u-a)<w+1 and abs(v-b)<h+1 for a,b in points.values())
                score = (count, r, abs(dy))
                if best is None or score < best:
                    best = score
                    loc = u, v, dx, dy, edge
            if best and best[0] == 0:
                break
        if best is None:
            continue
        u, v, dx, dy, edge = loc
        used.append((u,v,w,h))
        placed.append(text)
        cmd.pseudoatom("labels_"+name, pos=world(u,v), label=text, quiet=1)
        start, end = markers[idx]+5*unit, edge-9*unit
        lines.extend([CYLINDER, *world(x+start*dx, y+start*dy),
                      *world(u-end*dx, v-end*dy), 1.6*unit, *([.15,.19,.21]*2)])
    if placed:
        cmd.set("label_size", -52*unit, "labels_"+name)
        cmd.load_cgo(lines, "leaders_"+name)
    return placed


def draw(scene):
    cmd.reinitialize()
    cmd.set("max_threads", 4)
    ca = load_chain(scene)
    chain = list(ca.values())
    cmd.hide("everything")
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("field_of_view", 20)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient", 0.39)
    cmd.set("specular", 0.16)
    cmd.set("cartoon_sampling", 16)
    cmd.set("cartoon_loop_radius", 0.26)
    cmd.set("cartoon_oval_width", 0.25)
    cmd.set("cartoon_oval_length", 1.12)
    cmd.set("antialias", 2)
    cmd.set("label_font_id", 7)
    cmd.set("label_color", "black")
    cmd.set("label_outline_color", "white")
    cmd.set("label_position", [0,0,0])
    cmd.set("auto_zoom", 0)
    cmd.viewport(WIDTH, HEIGHT)
    cmd.set_color("backbone_gray", [0.76, 0.79, 0.81])
    cmd.set_color("important_green", [0, 0.55, 0.37])
    cmd.set_color("other_green", [0.22, 0.7, 0.55])
    cmd.set_color("catalytic_orange", [0.97, 0.42, 0.045])
    cmd.set_color("binding_violet", [0.47, 0.32, 0.79])
    cmd.color("backbone_gray", "protein_model")
    markers, labels, groups = {}, {}, {}

    def mark(a, name, color, radius):
        groups.setdefault(name, []).append(a.index)
        if a.index not in markers:
            markers[a.index] = radius
            sel = "protein_model and index %d" % a.index
            cmd.show("spheres", sel)
            cmd.set("sphere_color", color, sel)
            cmd.set("sphere_scale", radius / a.vdw, sel)

    for rank, site in enumerate(scene["sites"]):
        a = ca[site["auth"]]
        mark(a, "site_"+str(site["column"]), "important_green" if rank<3 else "other_green",
             1.95 if rank<3 else 1.6)
        if rank<3:
            labels[a.index] = site["aa"] + str(site["position"])

    for site in scene["anchors"]:
        a = ca[site["auth"]]
        shared = a.index in markers
        tag = site["aa"] + str(site["position"])
        if site["active"]:
            mark(a, "active_sites", "catalytic_orange", 1.95)
            if shared:
                tag += "*"
            labels[a.index] = tag
        if site["binding"]:
            mark(a, "binding_sites", "binding_violet", 1.6)
            if shared or site["active"]:
                labels[a.index] = tag + "+"
    for name, ids in groups.items():
        cmd.select_list(name, "protein_model", ids, mode="index")
        cmd.disable(name)

    cutoff = scene["focus_min_plddt"] if scene["source"] == "predicted" else 0
    region = focus_region(chain, markers, cutoff) if cutoff else chain
    cameras = dict(choose_views(region, markers, labels))
    cmd.show("cartoon", "protein_model")
    frame(chain, cameras["front"])
    cmd.scene("full_chain", "store")
    cmd.hide("cartoon")
    frame(region, cameras["front"])
    cmd.scene("markers", "store")
    cmd.show("cartoon", "byres overview_ca")
    views = {}
    for name, rotation in cameras.items():
        frame(region, rotation)
        if name == "front":
            cmd.scene("rotate", "store")
            cmd.turn("y", 180)
            cmd.scene("back", "store")
            frame(region, rotation)
        camera = cmd.get_view()
        placed = annotate(name, region, markers, labels)
        cmd.set_view(camera)
        cmd.scene(name, "store")
        views[name] = dict(first_auth=region[0].resi, last_auth=region[-1].resi,
                           ca_count=len(region), camera=list(camera), labels=placed)
        cmd.png(name + ".png", width=WIDTH, height=HEIGHT, dpi=600, ray=1, quiet=1)
        if placed:
            cmd.disable("labels_"+name)
            cmd.disable("leaders_"+name)
    cmd.scene("rotate", "recall", animate=0)
    cmd.save("sites.pse")
    report = dict(pymol_version=cmd.get_version()[0], width=WIDTH, height=HEIGHT,
                  focus_min_plddt=cutoff, views=views)
    Path("render_views.json").write_text(json.dumps(report, indent=2) + "\n")


draw(json.loads(Path("scene.json").read_text()))
cmd.quit()
