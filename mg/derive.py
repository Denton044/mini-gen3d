"""Character values worked out from the annotations and the fitted mesh, so the config only holds what was seen.

Every value records where it came from: "derived" (the formula here), or "override" (character.json
derived_overrides, used to keep a historic result or after a judged pass showed the formula is wrong). The ratios
below were set on the paladin, where they reproduce the hand-set values to within a few pixels / millimetres; a new
character's overlay and judging renders are the check that they still hold.
"""
import json

import numpy as np

FACE_KEYS = ("eye_l_outer", "eye_l_centre", "eye_l_inner", "eye_r_inner", "eye_r_centre", "eye_r_outer",
             "nose_tip", "mouth_l", "mouth_r", "lower_lip", "chin")


def visible(points):
    return {k: v for k, v in points.items() if v != "hidden"}


def derive(char, landmarks3d=None, mesh_bounds=None):
    """landmarks3d: fit_camera.py landmarks3d.json (dict name -> {xyz}); mesh_bounds: [[x,y,z] lo, hi] glTF."""
    out = {}

    def put(k, v, how):
        o = char.override(k)
        out[k] = {"value": o if o is not None else v, "source": "override" if o is not None else "derived",
                  "derived": v, "how": how}

    pts = visible(char.ann("front_landmarks", {}).get("points", {}))
    face2 = np.array([pts[k] for k in FACE_KEYS if k in pts], float)
    if len(face2) >= 3:
        lo, hi = face2.min(0), face2.max(0)
        c = (lo + hi) / 2
        half = max(hi - lo) / 2 * 1.4
        put("face_crop_px", [int(round(c[0] - half)), int(round(c[1] - half)), int(round(c[0] + half)), int(round(c[1] + half))],
            "square around the face landmarks, 1.4x their half extent")
        put("face_ecc_ellipse_px", [round(0.8 * half, 1), round(0.93 * half, 1)], "0.8 / 0.93 of the crop half size")
        put("fit_box_px", [int(round(c[0] - 1.83 * half)), int(round(c[1] - 0.4 * half - 1.83 * half)),
                           int(round(c[0] + 1.83 * half)), int(round(c[1] - 0.4 * half + 1.83 * half))],
            "head inspection box: 1.83x the crop half size, raised 0.4 half for the forehead and hair")
    if landmarks3d:
        P = np.array([v["xyz"] for k, v in landmarks3d.items() if k in FACE_KEYS and isinstance(v, dict) and "xyz" in v])
        if len(P) >= 3:
            cen = P.mean(0)
            rx, ry = (P[:, 0].max() - P[:, 0].min()) / 2 * 1.6, (P[:, 1].max() - P[:, 1].min()) / 2 * 1.6
            rz = 0.82 * rx
            r = lambda v: round(float(v), 4)
            how = "landmark centroid; radii 1.6x the landmark half extent, depth 0.82 of the width"
            chin_y = landmarks3d.get("chin", {}).get("xyz", [0, P[:, 1].min(), 0])[1]
            how_chin = "chin height minus 0.6 face radius"
            flat = _flat_face(char, landmarks3d, rx, ry)
            if flat:  # visible landmarks on one line (closed helm, eyes only): take the height from the face outline
                k, cy, ry2, bottom = flat
                cen = np.array([cen[0], cy, cen[2]])
                ry = ry2
                chin_y = bottom
                how = ("landmarks lie on one line (vertical extent < 0.4 of the width): centre height and ry from the "
                       "face outline, scaled by the landmarks' 3D/2D width ratio, ry 1.25x its half height")
                how_chin = "face outline bottom minus 0.6 face radius (chin hidden)"
            put("face_ellipsoid", [r(cen[0]), r(cen[1]), r(cen[2]), r(rx), r(ry), r(rz)], how)
            hair_ymin = r(chin_y - 0.6 * ry)
            put("hair_ymin", hair_ymin, how_chin)
            put("protect_face_blender", [r(cen[0]), r(cen[1]), r(rx), r(ry)], "face ellipse in the master's Blender x, z")
            head_c = [r(cen[0]), r(-(cen[2] - 1.6 * rz)), r(cen[1] + 0.01)]
            put("protect_head_blender", head_c, "behind the face by 1.6 face depths (Blender y = -glTF z)")
            put("protect_head_r", r(3.0 * rx), "3 face widths (reaches the ear tips on the paladin)")
            put("protect_head_zmin", hair_ymin, "same as hair_ymin")
            rect = char.ann("head_rect_px")
            if flat and rect:  # the face says little about the head here (helm, crown): frame head_rect_px instead
                k, lc = flat[0], _lm2d_centre(char, landmarks3d)
                put("frame_head_blender", [r(cen[0]), r(head_c[1] + 0.025),
                                           r(P[:, 1].mean() - ((rect[1] + rect[3]) / 2 - lc[1]) * k),
                                           r(1.05 * k * max(rect[2] - rect[0], rect[3] - rect[1]))],
                    "judging head views: head_rect_px mapped by the landmarks' 3D/2D width ratio, 1.05x its larger side")
            else:
                put("frame_head_blender", [r(cen[0]), r(head_c[1] + 0.025), r(cen[1] + 0.03), r(3.5 * ry)],
                    "judging head views: around the head centre, 3.5 face heights wide")
    if mesh_bounds is not None:
        lo, hi = np.array(mesh_bounds[0]), np.array(mesh_bounds[1])
        cb = (lo + hi) / 2
        size = float(max(hi - lo)) * 1.05
        put("frame_full_blender", [round(float(cb[0]), 3), round(float(-cb[2]), 3), round(float(cb[1]), 3), round(size, 3)],
            "mesh bounds centre, 1.05x the largest extent")
    return out


def _pairs(char, landmarks3d):
    """Landmarks visible in 2D and lifted to 3D: (names, 2D px array, 3D xyz array)."""
    pts = visible(char.ann("front_landmarks", {}).get("points", {}))
    names = [k for k in FACE_KEYS if k in pts and isinstance(landmarks3d.get(k), dict) and "xyz" in landmarks3d[k]]
    return names, np.array([pts[k] for k in names], float), np.array([landmarks3d[k]["xyz"] for k in names], float)


def _lm2d_centre(char, landmarks3d):
    return _pairs(char, landmarks3d)[1].mean(0)


def _flat_face(char, landmarks3d, rx, ry):
    """When the visible landmarks lie on one line (ry < 0.4 rx), the face height must come from the 'face' outline.
    Returns (units per px, centre y, ry, outline bottom y) in glTF units, or None. The scale is the landmarks' 3D x
    span over their 2D x span (front camera is orthographic; roll is small)."""
    face = (char.ann("outlines") or {}).get("face")
    if ry >= 0.4 * rx or not face:
        return None
    _, p2, p3 = _pairs(char, landmarks3d)
    span2 = p2[:, 0].max() - p2[:, 0].min()
    if len(p2) < 2 or span2 < 1:
        return None
    k = (p3[:, 0].max() - p3[:, 0].min()) / span2
    fy = np.array(face, float)[:, 1]
    ly, cy3 = p2[:, 1].mean(), p3[:, 1].mean()
    centre = cy3 - ((fy.min() + fy.max()) / 2 - ly) * k
    return k, centre, (fy.max() - fy.min()) / 2 * k * 1.25, cy3 - (fy.max() - ly) * k


def values(derived):
    return {k: v["value"] for k, v in derived.items()}


def load(path):
    return values(json.load(open(path)))
