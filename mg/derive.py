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
            put("face_ellipsoid", [r(cen[0]), r(cen[1]), r(cen[2]), r(rx), r(ry), r(rz)],
                "landmark centroid; radii 1.6x the landmark half extent, depth 0.82 of the width")
            chin_y = landmarks3d.get("chin", {}).get("xyz", [0, P[:, 1].min(), 0])[1]
            hair_ymin = r(chin_y - 0.6 * ry)
            put("hair_ymin", hair_ymin, "chin height minus 0.6 face radius")
            put("protect_face_blender", [r(cen[0]), r(cen[1]), r(rx), r(ry)], "face ellipse in the master's Blender x, z")
            head_c = [r(cen[0]), r(-(cen[2] - 1.6 * rz)), r(cen[1] + 0.01)]
            put("protect_head_blender", head_c, "behind the face by 1.6 face depths (Blender y = -glTF z)")
            put("protect_head_r", r(3.0 * rx), "3 face widths (reaches the ear tips on the paladin)")
            put("protect_head_zmin", hair_ymin, "same as hair_ymin")
            put("frame_head_blender", [r(cen[0]), r(head_c[1] + 0.025), r(cen[1] + 0.03), r(3.5 * ry)],
                "judging head views: around the head centre, 3.5 face heights wide")
    if mesh_bounds is not None:
        lo, hi = np.array(mesh_bounds[0]), np.array(mesh_bounds[1])
        cb = (lo + hi) / 2
        size = float(max(hi - lo)) * 1.05
        put("frame_full_blender", [round(float(cb[0]), 3), round(float(-cb[2]), 3), round(float(cb[1]), 3), round(size, 3)],
            "mesh bounds centre, 1.05x the largest extent")
    return out


def values(derived):
    return {k: v["value"] for k, v in derived.items()}


def load(path):
    return values(json.load(open(path)))
