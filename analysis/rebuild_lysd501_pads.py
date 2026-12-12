"""Regenerate the LYSD501 convex pads using only the installed CAD visual and USD rig.

Run with the SRB Python environment. Without --install this only verifies the result.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt
from scipy.spatial import ConvexHull

MODEL = (
    Path(__file__).resolve().parents[1]
    / "srb/assets/robot/mobile/ground/models/lysd501/robot.usda"
)
LEGS = ("FL", "FR", "RL", "RR")


def make_hull(stage: Usd.Stage) -> tuple[np.ndarray, np.ndarray]:
    """Fit a symmetric hull in the foot frame with a 7 by 25 mm support patch."""
    visual = UsdGeom.Mesh.Get(stage, "/Lysd501/FL_foot/visual/mesh")
    samples = np.asarray(visual.GetPointsAttr().Get(), dtype=float) * 1000
    samples[:, 1] = abs(samples[:, 1])
    samples = np.unique(samples[samples[:, 2] > -35.4], axis=0)
    # Millimetres. Mirror the four flat contact corners and preserve key CAD
    # extents before greedily refining the remaining curved profile.
    points = np.array(
        [
            [-3.5, 12.5, -36.0],
            [3.5, 12.5, -36.0],
            [-36, 11, 0.3],
            [-32, 15, -1.44],
            [19.45, 11, -25],
            [1.7, 11, 8.17],
            [15.45, 15, -24.6],
            [-9.27, 15, 3.57],
        ]
    )

    def mirror(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v, v * [1, -1, 1]])

    while len(points) < 48:
        hull = ConvexHull(mirror(points))
        offsets = (samples @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1)
        index = offsets.argmax()
        points = np.vstack([points, samples[index]])
        if offsets[index] < 0.25:
            break
    vertices = np.unique(np.round(mirror(points) / 1000, 6), axis=0).astype("f")
    vertices = vertices[ConvexHull(vertices).vertices]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    inward = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return vertices, faces


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install",
        action="store_true",
        help="Write the four generated pad meshes to the installed LYSD501 robot.usda",
    )
    args = parser.parse_args()
    if not MODEL.is_file() or not MODEL.with_name("visuals.usdc").is_file():
        parser.error(f"Install the LYSD501 USD rig and visuals in {MODEL.parent}")
    stage = Usd.Stage.Open(str(MODEL))
    source = stage.GetRootLayer().ExportToString()
    xyz, faces = make_hull(stage)
    for leg in LEGS:
        mesh = UsdGeom.Mesh.Get(stage, f"/Lysd501/{leg}_foot/pad_collision")
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
        mesh.GetFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype="i"))
        )
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.flatten()))
        mesh.GetExtentAttr().Set(
            [Gf.Vec3f(*xyz.min(0).tolist()), Gf.Vec3f(*xyz.max(0).tolist())]
        )
    edited = stage.GetRootLayer().ExportToString()
    if source == edited:
        print(
            "All four meshes match the generated hull.",
            len(xyz),
            "vertices,",
            len(faces),
            "triangles.",
        )
        return
    for a, b in zip(source.splitlines(), edited.splitlines(), strict=True):
        if a != b and not any(
            k in a
            for k in (
                "extent =",
                "faceVertexCounts =",
                "faceVertexIndices =",
                "points =",
            )
        ):
            raise RuntimeError("Unexpected USD change outside the mesh attributes.")
    if not args.install:
        raise SystemExit(
            "Mesh differs. To apply the generated geometry run again with --install."
        )
    if MODEL.read_text() != source:
        raise RuntimeError(
            "The USD file changed or cannot be round-tripped losslessly."
        )
    with NamedTemporaryFile(dir=MODEL.parent, delete=False, mode="w") as output:
        temporary = Path(output.name)
        output.write(edited)
    try:
        temporary.chmod(MODEL.stat().st_mode)
        temporary.replace(MODEL)
    finally:
        temporary.unlink(missing_ok=True)
    print("Updated four contact meshes in", MODEL)


if __name__ == "__main__":
    main()
