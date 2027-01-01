"""Ready-made library definitions (seed fields, arXiv categories, queries).

A preset is only a template: :func:`create_from_preset` writes it to
``data/libraries/<slug>/library.json``, after which the library is edited and
grown like any other. Main-field descriptors are what the LLM reads when
routing a question or classifying a paper, so each says what belongs there
and, where confusion is likely, what does not.

Custom libraries: :func:`propose_fields` asks the local model for a first set
of main fields from a name + description, for the user to review.
"""
from __future__ import annotations

import re

from research_rag.library import Library, create_library, slugify

PRESETS: dict[str, dict] = {
    "optics": {
        "name": "Optics & Photonics",
        "descriptor": (
            "Classical and applied optics and photonics: optical system and lens "
            "design, imaging, lasers, nonlinear and ultrafast optics, integrated "
            "photonics, nanophotonics and metamaterials, fiber optics and optical "
            "communication, quantum optics, optical metrology and spectroscopy."
        ),
        "arxiv_categories": ["physics.optics", "physics.app-ph"],
        "seed_fields": {
            "optical_system_design_and_imaging": (
                "Design and analysis of optical systems and imaging: lens and "
                "freeform-surface design, aberration theory and correction, ray "
                "tracing and optimization, microscopes, telescopes, cameras, "
                "computational and adaptive optics, holography, illumination "
                "optics and optical tolerancing."
            ),
            "lasers_and_light_sources": (
                "Generation of light: laser physics and engineering (solid-state, "
                "fiber, semiconductor, gas lasers), mode-locking, frequency "
                "stabilization, high-power and tunable lasers, LEDs, "
                "supercontinuum and other coherent or incoherent sources."
            ),
            "nonlinear_and_ultrafast_optics": (
                "Nonlinear optical effects and ultrashort pulses: harmonic "
                "generation, parametric processes, Kerr effects, solitons, "
                "frequency combs, attosecond and femtosecond science, pulse "
                "shaping and characterization."
            ),
            "integrated_photonics": (
                "Light on a chip: silicon and lithium-niobate photonics, "
                "waveguides, microresonators, modulators, photonic integrated "
                "circuits, on-chip detectors and photonic computing hardware."
            ),
            "nanophotonics_and_metamaterials": (
                "Light-matter interaction at the nanoscale: plasmonics, "
                "metasurfaces and metalenses, metamaterials, photonic crystals, "
                "topological photonics and near-field optics."
            ),
            "fiber_and_optical_communications": (
                "Optical fibers and communication links: fiber design and "
                "propagation, amplifiers, free-space optical links, optical "
                "networking, coherent transmission and fiber sensors."
            ),
            "quantum_optics": (
                "Quantum states of light and their use: single photons, "
                "squeezing, entanglement, cavity QED, quantum optical "
                "measurement, and photonic quantum technologies."
            ),
            "optical_metrology_and_spectroscopy": (
                "Measuring with light: interferometry, spectroscopy, optical "
                "sensing, polarimetry, LiDAR, optical testing of surfaces and "
                "components, and precision optical measurement."
            ),
        },
        "seed_queries": [
            "freeform optical system design",
            "lens design aberration correction optimization",
            "computational imaging",
            "adaptive optics wavefront correction",
            "metalens metasurface imaging",
            "integrated photonics microresonator",
            "ultrafast laser pulse generation",
            "optical frequency comb",
            "fiber laser high power",
            "optical interferometry metrology",
        ],
    },
    "condensed_matter": {
        "name": "Condensed Matter Physics",
        "descriptor": (
            "Physics of solids and liquids: superconductivity, strongly "
            "correlated electrons, topological and quantum materials, "
            "semiconductors and mesoscale/nanoscale physics, magnetism and "
            "spintronics, soft matter, materials science, statistical mechanics "
            "and quantum gases."
        ),
        "arxiv_categories": [
            "cond-mat.supr-con", "cond-mat.str-el", "cond-mat.mes-hall",
            "cond-mat.mtrl-sci", "cond-mat.soft", "cond-mat.stat-mech",
            "cond-mat.quant-gas", "cond-mat.dis-nn",
        ],
        "seed_fields": {
            "superconductivity": (
                "Superconducting materials and phenomena: conventional and "
                "unconventional superconductors, cuprates and iron-based "
                "materials, pairing mechanisms, vortices, Josephson effects and "
                "superconducting devices."
            ),
            "strongly_correlated_electrons": (
                "Many-body electron systems where interactions dominate: Mott "
                "physics, heavy fermions, quantum magnetism, quantum spin "
                "liquids, Hubbard-type models and numerical many-body methods."
            ),
            "topological_and_quantum_materials": (
                "Topological phases and quantum materials: topological insulators "
                "and semimetals, Weyl/Dirac systems, Berry phase effects, quantum "
                "Hall physics, moire and twisted 2D materials."
            ),
            "semiconductors_and_mesoscale_physics": (
                "Electronic transport and devices at small scales: semiconductors, "
                "quantum dots, nanowires, 2D materials such as graphene, "
                "mesoscopic transport and quantum coherent devices."
            ),
            "magnetism_and_spintronics": (
                "Magnetic order and spin-based phenomena: ferromagnets and "
                "antiferromagnets, magnons, skyrmions, spin transport, spin-orbit "
                "torque and magnetic devices."
            ),
            "soft_matter": (
                "Soft and complex materials: polymers, colloids, liquid crystals, "
                "active matter, granular and biological soft matter, glasses and "
                "rheology."
            ),
            "materials_science": (
                "Synthesis, structure and properties of materials: first-principles "
                "and DFT calculations, crystal growth, defects, phase diagrams, "
                "thermal/mechanical/electronic properties and materials discovery."
            ),
            "statistical_mechanics_and_quantum_gases": (
                "Statistical physics and ultracold matter: phase transitions, "
                "critical phenomena, non-equilibrium dynamics, disordered systems, "
                "Bose-Einstein condensates and cold atoms in optical lattices."
            ),
        },
        "seed_queries": [
            "unconventional superconductivity pairing",
            "quantum spin liquid",
            "topological insulator surface states",
            "twisted bilayer graphene moire",
            "quantum dot transport",
            "skyrmion spintronics",
            "density functional theory materials properties",
            "active matter",
            "Bose-Einstein condensate optical lattice",
            "many-body localization",
        ],
    },
}


def create_from_preset(key: str) -> Library:
    p = PRESETS[key]
    return create_library(
        p["name"],
        p["descriptor"],
        dict(p["seed_fields"]),
        slug=key,
        arxiv_categories=p["arxiv_categories"],
        seed_queries=p["seed_queries"],
    )


def propose_fields(name: str, description: str, n: int = 7) -> dict[str, str]:
    """Ask the local model for ``n`` main fields for a new library.

    Returns {snake_case_name: one-sentence descriptor}. The weak model's
    output is parsed leniently; the UI shows the result for the user to edit
    before the library is created.
    """
    from research_rag.llm import generate

    prompt = (
        f"I am building a research-paper library on: {name}.\n"
        f"Description: {description}\n\n"
        f"Split this area into {n} broad, non-overlapping main research fields "
        "that together cover it. For each field write one line in EXACTLY this "
        "format:\n"
        "field_name: one sentence describing what research belongs there\n"
        "Use short snake_case names. Output only the lines."
    )
    fields: dict[str, str] = {}
    for line in generate(prompt).splitlines():
        m = re.match(r"^\s*(?:[-*\d.)\s]+)?\**([A-Za-z][\w \-/&]{1,60}?)\**\s*:\s*(.+)$", line)
        if not m:
            continue
        key = slugify(m.group(1))[:64]
        if key and key not in fields:
            fields[key] = m.group(2).strip()
        if len(fields) >= n:
            break
    return fields
