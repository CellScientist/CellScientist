"""Shared publication standards for LLM-generated scientific figures.

The project has two plotting entry points (stage plotting and final
aggregation). Keeping the visual contract here prevents one entry point from
silently choosing an interactive dashboard style that is unsuitable for a
paper.
"""


SCIENTIFIC_PLOTTING_GUIDELINES = (
    "SCIENTIFIC PUBLICATION FIGURE STANDARD (MANDATORY):",
    "Use a light publication style for every figure: white figure background and white axes background. Do not use dark themes, near-black backgrounds, gradients, or transparent backgrounds.",
    "Use dark, high-contrast text for titles, axis labels, tick labels, annotations, and legends. Set the figure and axes facecolors explicitly so the output is independent of the host Matplotlib theme.",
    "Before creating figures, explicitly configure Matplotlib for print output (white figure/axes/savefig facecolors, dark text, and transparent=False); do not rely on the host rcParams or an interactive display theme.",
    "Use a color-blind-safe, print-safe palette with restrained colors; do not use a dashboard or UI visual style.",
    "Every axis must have a descriptive label and unit or scale when applicable. Use an informative title or caption-level annotation that identifies the measured quantity and cohort.",
    "Treat categorical variables as categorical: use their actual labels, never integer codes as a numeric axis.",
    "Do not put quantities with incompatible units or ranges on one shared axis. Use separate subplots or an explicitly labeled secondary axis.",
    "Do not join unordered records with lines or use an anonymous record index when a meaningful group, donor, cohort, or threshold ordering is available. Use points, dot plots, forest plots, box plots, or other appropriate encodings.",
    "Show sample sizes and uncertainty (confidence intervals, standard errors, or an explicit statement that uncertainty is unavailable) whenever the artifact supports them.",
    "Use only values present in the cataloged experiment artifacts. Never create dummy curves, placeholder bars, synthetic fallback values, or random values just to fill a panel; skip an unsupported panel and print a clear reason.",
    "Use readable figure dimensions, constrained_layout or tight_layout, bbox_inches='tight', dpi=300, and a non-transparent white save background. Check that labels, legends, and annotations are not clipped or overlapping.",
    "Keep each saved figure suitable for a paper page: do not let either physical dimension exceed 8 inches or use an aspect ratio above 4:1. Never make figure height grow linearly with the number of rows. If a sensitivity table has many configurations, summarize it in compact grouped panels or a table and keep labels legible at final print size.",
    "Use human-readable display labels (replace underscores), keep legends visible without covering data, give every PNG a unique descriptive filename, and close every figure after saving.",
    "Prefer a small number of scientifically informative figures over decorative or redundant panels. A table is preferable when a plot would contain only one or two numbers.",
)


SCIENTIFIC_PLOTTING_SYSTEM_RULES = "\n".join(
    f"- {rule}" for rule in SCIENTIFIC_PLOTTING_GUIDELINES
)
