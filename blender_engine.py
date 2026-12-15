def select_render_engine(available_engines, requested):
    available = set(available_engines)
    if requested != "CYCLES":
        raise ValueError("This pipeline only supports the Blender Cycles engine.")
    if "CYCLES" not in available:
        raise RuntimeError("This Blender build does not provide the Cycles engine.")
    return "CYCLES"


def activate_cycles_cpu(scene, requested="CYCLES"):
    if requested != "CYCLES":
        raise ValueError("This pipeline only supports the Blender Cycles engine.")
    # Add-on engines can be absent from RNA's static enum_items even when registered.
    try:
        scene.render.engine = "CYCLES"
    except TypeError as error:
        raise RuntimeError("This Blender build does not provide the Cycles engine.") from error
    configure_cycles_cpu(scene)


def configure_cycles_cpu(scene):
    cycles = scene.cycles
    cycles.device = "CPU"
    cycles.samples = 16
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.05
    cycles.use_denoising = True
    cycles.max_bounces = 2
    cycles.diffuse_bounces = 1
    cycles.glossy_bounces = 1
    cycles.transmission_bounces = 0
    cycles.volume_bounces = 0
    cycles.transparent_max_bounces = 2
    if hasattr(cycles, "denoiser"):
        cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.render.use_persistent_data = True
