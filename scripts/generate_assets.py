"""Procedural asset generation for 3D explainer episodes."""
import bpy
import math
from pathlib import Path

def create_inhaler_asset(output_path: Path):
    """Create a procedural metered-dose inhaler model."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Canister (cylinder)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=4, location=(0, 0, 2))
    canister = bpy.context.active_object
    canister.name = "Canister"
    
    # Actuator (L-shaped)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.8, 4.5))
    actuator = bpy.context.active_object
    actuator.name = "Actuator"
    actuator.scale = (0.8, 0.4, 0.3)
    
    # Nozzle
    bpy.ops.mesh.primitive_cone_add(radius1=0.15, radius2=0.05, depth=0.5, location=(0, 1.2, 4.5))
    nozzle = bpy.context.active_object
    nozzle.name = "Nozzle"
    
    # Mouthpiece
    bpy.ops.mesh.primitive_cylinder_add(radius=0.4, depth=1, location=(0, 1.8, 4.5))
    mouthpiece = bpy.context.active_object
    mouthpiece.name = "Mouthpiece"
    
    # Cap
    bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=0.5, location=(0, 2.2, 4.5))
    cap = bpy.context.active_object
    cap.name = "Cap"
    
    # Internal parts
    # Propellant chamber
    bpy.ops.mesh.primitive_cylinder_add(radius=0.4, depth=3.5, location=(0, 0, 1.75))
    propellant = bpy.context.active_object
    propellant.name = "PropellantChamber"
    
    # Metering valve
    bpy.ops.mesh.primitive_cylinder_add(radius=0.1, depth=0.3, location=(0, 0.8, 4.2))
    valve = bpy.context.active_object
    valve.name = "MeteringValve"
    
    # Dip tube
    bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=4, location=(0, 0.2, 2))
    dip_tube = bpy.context.active_object
    dip_tube.name = "DipTube"
    
    # Parent all to inhaler root
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = "Inhaler"
    
    for obj in [canister, actuator, nozzle, mouthpiece, cap, propellant, valve, dip_tube]:
        obj.parent = root
    
    # Materials
    create_materials()
    
    # Export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(output_path))

def create_earth_sun_asset(output_path: Path):
    """Create Earth-Sun system for seasons demonstration."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Sun
    bpy.ops.mesh.primitive_uv_sphere_add(radius=2, location=(0, 0, 0))
    sun = bpy.context.active_object
    sun.name = "Sun"
    
    # Earth
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(8, 0, 0))
    earth = bpy.context.active_object
    earth.name = "Earth"
    
    # Earth axis
    bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=1.2, location=(8, 0, 0), rotation=(0, 0.409, 0))  # 23.5 deg
    axis = bpy.context.active_object
    axis.name = "EarthAxis"
    
    # Equator ring
    bpy.ops.mesh.primitive_torus_add(location=(8, 0, 0), major_radius=0.55, minor_radius=0.01)
    equator = bpy.context.active_object
    equator.name = "Equator"
    
    # Poles
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(8, 0, 0.6))
    north = bpy.context.active_object
    north.name = "NorthPole"
    
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(8, 0, -0.6))
    south = bpy.context.active_object
    south.name = "SouthPole"
    
    # Orbit path
    bpy.ops.curve.primitive_bezier_circle_add(radius=8, location=(0, 0, 0))
    orbit = bpy.context.active_object
    orbit.name = "OrbitPath"
    
    # Sunlight rays (particles)
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    rays = bpy.context.active_object
    rays.name = "SunlightRays"
    
    # Parent Earth and axis
    axis.parent = earth
    
    # Root
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = "EarthSunSystem"
    sun.parent = root
    earth.parent = root
    orbit.parent = root
    rays.parent = root
    
    # Materials
    create_materials()
    
    # Export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(output_path))

def create_cell_asset(output_path: Path):
    """Create a human cell with major organelles."""
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Cell membrane
    bpy.ops.mesh.primitive_uv_sphere_add(radius=3, location=(0, 0, 0))
    membrane = bpy.context.active_object
    membrane.name = "CellMembrane"
    
    # Cytoplasm
    bpy.ops.mesh.primitive_uv_sphere_add(radius=2.8, location=(0, 0, 0))
    cytoplasm = bpy.context.active_object
    cytoplasm.name = "Cytoplasm"
    
    # Nucleus
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.9, location=(-0.5, 0, 0.3))
    nucleus = bpy.context.active_object
    nucleus.name = "Nucleus"
    
    # Nuclear envelope
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.95, location=(-0.5, 0, 0.3))
    envelope = bpy.context.active_object
    envelope.name = "NuclearEnvelope"
    
    # Nucleolus
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.25, location=(-0.6, 0, 0.3))
    nucleolus = bpy.context.active_object
    nucleolus.name = "Nucleolus"
    
    # DNA
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(-0.4, 0, 0.3))
    dna = bpy.context.active_object
    dna.name = "DNA"
    
    # Rough ER
    bpy.ops.mesh.primitive_torus_add(location=(-0.5, 0.5, 0.3), major_radius=0.6, minor_radius=0.15)
    rough_er = bpy.context.active_object
    rough_er.name = "RoughER"
    
    # Ribosomes (small spheres)
    for i in range(8):
        angle = i * 0.785
        x = -0.5 + 0.5 * math.cos(angle)
        y = 0.5 + 0.5 * math.sin(angle)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=(x, y, 0.3))
        rib = bpy.context.active_object
        rib.name = f"Ribosome_{i}"
        rib.parent = rough_er
    
    # Smooth ER
    bpy.ops.mesh.primitive_torus_add(location=(0.5, -0.5, 0), major_radius=0.5, minor_radius=0.1)
    smooth_er = bpy.context.active_object
    smooth_er.name = "SmoothER"
    
    # Golgi
    for i in range(5):
        bpy.ops.mesh.primitive_plane_add(size=0.3, location=(1.2, -0.5 + i*0.2, 0.2))
        g = bpy.context.active_object
        g.name = f"GolgiCisterna_{i}"
    
    # Vesicles
    for i in range(6):
        angle = i * 1.047
        x = 1.5 + 0.4 * math.cos(angle)
        y = -0.5 + 0.4 * math.sin(angle)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(x, y, 0.2))
        v = bpy.context.active_object
        v.name = f"Vesicle_{i}"
    
    # Mitochondria
    for i in range(4):
        angle = i * 1.57
        x = -1.5 + 0.5 * math.cos(angle)
        y = -1.0 + 0.5 * math.sin(angle)
        bpy.ops.mesh.primitive_capsule_add(radius=0.15, height=0.6, location=(x, y, -0.2))
        m = bpy.context.active_object
        m.name = f"Mitochondria_{i}"
    
    # Lysosomes
    for i in range(3):
        angle = i * 2.094
        x = -0.5 + 0.8 * math.cos(angle)
        y = 1.0 + 0.8 * math.sin(angle)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(x, y, -0.3))
        l = bpy.context.active_object
        l.name = f"Lysosome_{i}"
    
    # ATP particles
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    atp = bpy.context.active_object
    atp.name = "ATP"
    
    # Parent hierarchy
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = "Cell"
    
    for obj in [membrane, cytoplasm, nucleus, envelope, nucleolus, dna, rough_er, smooth_er]:
        obj.parent = root
    
    # Materials
    create_materials()
    
    # Export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(output_path))

def create_materials():
    """Create standard materials for all assets."""
    # Metal
    if "Metal" not in bpy.data.materials:
        mat = bpy.data.materials.new(name="Metal")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.7, 0.7, 0.75, 1)
            bsdf.inputs["Metallic"].default_value = 1.0
            bsdf.inputs["Roughness"].default_value = 0.2
    
    # Plastic
    if "Plastic" not in bpy.data.materials:
        mat = bpy.data.materials.new(name="Plastic")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.2, 0.2, 0.25, 1)
            bsdf.inputs["Roughness"].default_value = 0.4
    
    # Glass/Transparent
    if "Glass" not in bpy.data.materials:
        mat = bpy.data.materials.new(name="Glass")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 1.0, 0.3)
            bsdf.inputs["Transmission"].default_value = 0.9
            bsdf.inputs["Roughness"].default_value = 0.05
    
    # Emission (for sun, ATP)
    if "Emission" not in bpy.data.materials:
        mat = bpy.data.materials.new(name="Emission")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Emission Color"].default_value = (1, 0.9, 0.5, 1)
            bsdf.inputs["Emission Strength"].default_value = 10.0
    
    # Biology colors
    bio_colors = {
        "Nucleus": (0.4, 0.2, 0.6, 1),
        "ER": (0.8, 0.3, 0.3, 1),
        "Golgi": (0.3, 0.6, 0.8, 1),
        "Mitochondria": (0.9, 0.4, 0.2, 1),
        "Lysosome": (0.6, 0.8, 0.3, 1),
        "Ribosome": (0.9, 0.9, 0.3, 1),
        "Membrane": (0.3, 0.5, 0.7, 0.5),
        "Cytoplasm": (0.6, 0.6, 0.7, 0.3),
    }
    
    for name, color in bio_colors.items():
        if name not in bpy.data.materials:
            mat = bpy.data.materials.new(name=name)
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            bsdf = nodes.get("Principled BSDF")
            if bsdf:
                if len(color) == 4:
                    bsdf.inputs["Base Color"].default_value = color
                    if color[3] < 1.0:
                        bsdf.inputs["Transmission"].default_value = 1.0 - color[3]
                        bsdf.inputs["Roughness"].default_value = 0.3
                else:
                    bsdf.inputs["Base Color"].default_value = (*color, 1)

if __name__ == "__main__":
    import sys
    asset_type = sys.argv[-1] if len(sys.argv) > 1 else "all"
    assets_dir = Path(__file__).parent.parent / "assets"
    
    if asset_type in ("inhaler", "all"):
        create_inhaler_asset(assets_dir / "inhaler" / "inhaler.glb")
    if asset_type in ("earth_seasons", "all"):
        create_earth_sun_asset(assets_dir / "earth_seasons" / "earth_sun.glb")
    if asset_type in ("cell_biology", "all"):
        create_cell_asset(assets_dir / "cell_biology" / "cell.glb")