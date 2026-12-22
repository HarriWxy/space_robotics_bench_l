"""Package a two-stage Apollo lander for use in a separate USD physics scene.

Run with the SRB Python environment. The descent body is kinematic. To release
the dynamic ascent body, disable /root/base/InterstageJoint in the host scene
and apply thrust along the ascent body's local +Z axis.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from srb.cli.commands.agent_snapshot_apollo_asset import (
    NOZZLE_EXIT_M,
    add_collision_proxies,
    build_stages,
)
from srb.cli.commands.agent_snapshot_apollo_physics import simulate_ascent
from srb.utils.path import SRB_ASSETS_DIR_SRB_ROBOT


def _assemble(stage: Usd.Stage) -> None:
    """Add the dry hardware, initial wet mass and a releasable four-lug lock."""
    ascent, descent = build_stages(stage, stage.GetDefaultPrim())
    stage.RemovePrim("/root/base/apollo_lander")
    add_collision_proxies(stage, ascent, descent)
    for part in (ascent, descent):
        body = UsdPhysics.RigidBodyAPI.Apply(part.GetPrim())
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(part.GetPath() == descent.GetPath())
        part.AddTranslateOp().Set(Gf.Vec3d(0.0))
        part.AddOrientOp().Set(Gf.Quatf(1.0))

    parameters = simulate_ascent((1, 0, 0, 0), 0).metadata
    mass = UsdPhysics.MassAPI.Apply(ascent.GetPrim())
    mass.CreateMassAttr(parameters["initial_mass_kg"])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*parameters["center_of_mass_body_m"]))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*parameters["inertia_diagonal_kg_m2"]))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
    nozzle = UsdGeom.Xform.Define(stage, ascent.GetPath().AppendChild("NozzleExit"))
    nozzle.AddTranslateOp().Set(Gf.Vec3d(*NOZZLE_EXIT_M))

    # The stage origins coincide. Put both anchor frames at the centre of the
    # plane where the four upper lugs meet the sockets on the descent deck.
    lock = UsdPhysics.FixedJoint.Define(stage, "/root/base/InterstageJoint")
    lock.CreateBody0Rel().SetTargets([descent.GetPath()])
    lock.CreateBody1Rel().SetTargets([ascent.GetPath()])
    lock.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 2.97))
    lock.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 2.97))
    lock.CreateJointEnabledAttr(True)
    lock.CreateCollisionEnabledAttr(False)


def prepare_apollo_lander(output: Path) -> None:
    """Publish the completed package only after verifying its bundled textures."""
    source = SRB_ASSETS_DIR_SRB_ROBOT / "lander" / "apollo.usdz"
    if output.suffix != ".usdz":
        raise ValueError("Output must be a .usdz file")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        folder = Path(scratch).resolve()
        with ZipFile(source) as archive:
            archive.extractall(folder)
        stage = Usd.Stage.Open(str(folder / "main.usdc"))
        _assemble(stage)
        # A new crate drops the removed, unsplit mesh from the binary file.
        layer_path = folder / "apollo.usdc"
        stage.GetRootLayer().Export(str(layer_path))
        package = folder / "lander.usdz"
        if not UsdUtils.CreateNewUsdzPackage(
            Sdf.AssetPath(str(layer_path)), str(package)
        ):
            raise RuntimeError("Failed to package the Apollo lander")
        packed = Usd.Stage.Open(str(package))
        for prim in packed.Traverse():
            if prim.IsA(UsdShade.Shader):
                shader = UsdShade.Shader(prim)
                if shader.GetIdAttr().Get() == "UsdUVTexture":
                    texture = shader.GetInput("file").Get()
                    if not texture.resolvedPath.startswith(f"{package}["):
                        raise RuntimeError(f"Unbundled texture on {prim.GetPath()}")
        output.hardlink_to(package)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New .usdz file")
    args = parser.parse_args()
    try:
        prepare_apollo_lander(args.output)
    except FileExistsError:
        parser.error(f"Output already exists. Choose a new path for {args.output}")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Packaged Apollo lander in {args.output}")


if __name__ == "__main__":
    main()
