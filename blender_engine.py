def select_render_engine(available_engines, requested):
    available = set(available_engines)
    if requested == "WORKBENCH":
        for engine in (
            "BLENDER_WORKBENCH",
            "BLENDER_EEVEE_NEXT",
            "BLENDER_EEVEE",
            "CYCLES",
        ):
            if engine in available:
                return engine
        raise RuntimeError(
            "This Blender build provides none of Workbench, Eevee, or Cycles."
        )

    if requested == "EEVEE":
        for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            if engine in available:
                return engine
        raise RuntimeError("This Blender build does not provide the Eevee engine.")

    if requested == "CYCLES":
        if "CYCLES" in available:
            return "CYCLES"
        raise RuntimeError("This Blender build does not provide the Cycles engine.")

    raise ValueError("BLENDER_RENDER_ENGINE must be EEVEE, CYCLES, or WORKBENCH.")
