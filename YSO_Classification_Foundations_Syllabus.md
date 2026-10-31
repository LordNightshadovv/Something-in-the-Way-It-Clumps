# Understanding the physics behind YSO classification

Prepared by Codex, 29 October 2026. A learning syllabus for a NotebookLM slide deck, tailored to the questions in this chat.

## Purpose and audience

Teach the foundations needed to understand why infrared color-based YSO classification works, where it fails, and what a decision boundary actually means. The learner can follow Gutermuth Appendix A algebra but wants a deeper physical and graphical understanding. Assume basic algebra and limited astronomy; introduce every technical term before using it.

This is a conceptual course, not a slide-by-slide retelling of the papers or a catalogue of classification inequalities. Prioritize color–color diagrams, color–magnitude diagrams, loci, reddening, infrared excess, T Tauri stars, and classical Be stars.

## Source roles and focused reading

Use **OpenStax Astronomy 2e** as the introductory backbone. If a different edition is uploaded, match section titles rather than assuming identical pagination. Cite textbook section numbers on slides.

| Source | Selected material | Role |
|---|---|---|
| [OpenStax §5.1, The Behavior of Light](https://openstax.org/books/astronomy-2e/pages/5-1-the-behavior-of-light) | Wavelength, frequency, distance and apparent brightness | Minimal light prerequisites |
| [§5.2, The Electromagnetic Spectrum](https://openstax.org/books/astronomy-2e/pages/5-2-the-electromagnetic-spectrum) | Infrared and thermal radiation | Interpret spectra and temperature |
| [§5.3, Spectroscopy in Astronomy](https://openstax.org/books/astronomy-2e/pages/5-3-spectroscopy-in-astronomy) | Continuum, absorption and emission spectra | Separate broadband colors from spectral lines |
| [§17.1, The Brightness of Stars](https://openstax.org/books/astronomy-2e/pages/17-1-the-brightness-of-stars) | Brightness, luminosity and magnitudes | Photometric vocabulary |
| [§17.2, Colors of Stars](https://openstax.org/books/astronomy-2e/pages/17-2-colors-of-stars) | Filters and color indices | Core preparation for color diagrams |
| [§18.4, The H–R Diagram](https://openstax.org/books/astronomy-2e/pages/18-4-the-h-r-diagram) | Axes and stellar sequences | Learn to interpret a population diagram |
| [§20.3, Cosmic Dust](https://openstax.org/books/astronomy-2e/pages/20-3-cosmic-dust) | Absorption, scattering and reddening | Foreground dust versus intrinsic emission |
| [§21.1, Star Formation](https://openstax.org/books/astronomy-2e/pages/21-1-star-formation) | Protostars, disks and T Tauri stars | Young-star physical context |
| [§22.4, Further Evolution of Stars](https://openstax.org/books/astronomy-2e/pages/22-4-further-evolution-of-stars) | Late stellar evolution and mass loss | Brief background for evolved-star contaminants |
| [Rivinius, Carciofi & Martayan, Classical Be Stars](https://arxiv.org/pdf/1310.3962) | Opening definitions and comparisons, PDF pp. 1–7; §1.2.3 on p. 9; opening observables/continuum discussion, pp. 9–11 | Specialist treatment of Be stars and their disks |

The Be review is 87 pages; do not assign it all. Use the selected passages to explain rapidly rotating B stars, gaseous decretion disks, their continuum excess, and the distinction from Herbig Ae/Be stars. Omit detailed disk dynamics, polarimetry, binaries, and rotation modelling unless an optional appendix is requested. Page numbers above are one-based PDF pages of the linked version.

**Source boundary:** these two resources provide foundations, not the complete G09/K&L algorithms or the original calibration of the classical T Tauri color locus. Mark schematic exercises as teaching constructions. Do not invent numerical loci, reddening coefficients, survey transformations, or empirical cutoffs and attribute them to these sources. If exact rules or a calibrated T Tauri locus are needed, state that the original methodological source must also be supplied.

## Suggested deck: 28 slides in eight modules

Use the sequence below. Each module should move from a physical picture to a diagram or calculation, then a question the learner can answer. Put short answers on the next slide or in a compact answer panel. Favor annotated figures over paragraphs; use approximately one main idea per slide.

### 1. What are we measuring? — 3 slides

**Learning goal:** distinguish the source, its spectrum, and a measurement through a filter.

- Introduce wavelength and the visible/near-infrared/mid-infrared regions.
- Distinguish a continuous spectrum, a spectral emission line, and a broad filter band. Explain why a filter measurement samples a wavelength range rather than one atom's emission line.
- Introduce stellar photosphere and spectral energy distribution (SED). Label the plotted quantity: flux density per frequency and per wavelength are not interchangeable curves.
- Use J, H, and Ks as examples of named near-infrared bands; use 3.6 and 4.5 microns as examples of wavelength-labelled bands. Explain these as teaching context, not material necessarily covered by the uploaded textbook.

**Visual:** one schematic spectrum with several shaded filter windows; distinguish those windows from a narrow emission line.

**Checkpoint:** Is an H-band detection evidence of hydrogen-line emission? Explain why the name alone does not establish that.

### 2. Magnitudes and colors — 4 slides

**Learning goal:** calculate a color and interpret its sign without confusing flux, luminosity and magnitude.

- Explain apparent brightness versus intrinsic luminosity and the effect of distance.
- Distinguish apparent magnitude (视星等), absolute magnitude (绝对星等), and mag as a magnitude unit.
- Introduce the logarithmic convention and band-specific reference flux, using only:

  \[m=-2.5\log_{10}(F/F_0),\qquad C=m_{\rm short}-m_{\rm long}.\]

- Work through magnitudes 12 and 10 giving a color of 2 mag. Compare with 12 and 11.
- Explain that “redder” describes relatively stronger long-wavelength emission in a specified color system. A positive color does not automatically imply greater absolute long-wavelength flux density: the reference fluxes matter.

**Visual:** a two-band brightness sketch paired with the subtraction, plus an arrow labelled “redder in this color.”

**Checkpoint:** Does moving a source farther away change its color if both bands dim by the same factor and extinction is unchanged?

### 3. Reading color–color and color–magnitude diagrams — 5 slides

**Learning goal:** translate measured magnitudes into a point and an inequality into a region.

- A color–color diagram compares two magnitude differences. A color–magnitude diagram compares one difference with a magnitude.
- Plot a fictional source with A=12, B=11, C=10.5 at x=A−B=1 and y=B−C=0.5. Explicitly label the example synthetic.
- Explain why magnitude axes often place brighter objects toward the top; read each axis rather than assuming every plot follows the same convention.
- Compare a color–magnitude diagram with an H–R diagram. Apparent magnitude is not luminosity without distance/extinction information.
- Define a **locus** as the line, curve or region traced by a family of objects in the chosen coordinates. It is not a physical location in space or necessarily an evolutionary track. Distinguish a locus, observed scatter, a fitted relation, and a classification boundary.
- Illustrate AND conditions as the intersection of allowed regions and OR conditions as their union. Use visibly fictional thresholds, not counterfeit G09 rules.

**Visual:** build the same point from its three measurements, then add a schematic stellar locus and two shaded decision regions.

**Checkpoint:** Does lying near a locus prove that a source belongs to that population? What information might overlap?

### 4. Extinction, reddening and dereddening — 4 slides

**Learning goal:** explain how foreground dust moves a point without changing the star's underlying evolutionary state.

- Extinction removes light from the direct beam through absorption and scattering. Reddening is the change in relative colors; they are related but not synonyms.
- Shorter wavelengths are generally more attenuated over the relevant optical/near-infrared range. Avoid presenting this as a universal monotonic law across all infrared features.
- Introduce just two equations:

  \[m_{\lambda,\rm obs}=m_{\lambda,0}+A_\lambda,\]
  \[E(A-B)=(A-B)_{\rm obs}-(A-B)_0=A_A-A_B.\]

  Clarify that A and B inside a color label denote bands, whereas subscripted extinction A denotes dimming in magnitudes; use words or alternate band names if this notation distracts.
- Draw a reddening vector and explain how an assumed extinction law determines its direction. Dereddening moves backward along it toward an assumed intrinsic reference locus.
- Explain conceptually how J/H/K colors and ordinary-star or T Tauri reference loci can constrain a correction. This is an inference with assumptions, not a direct dust measurement or a claim that stars emit no light in those bands.
- Include ambiguous intersections and measurement scatter. Dust can also push a source below a detection limit, causing sample incompleteness.

**Checkpoint:** Why can an incorrect intrinsic-locus assumption produce an incorrect extinction correction?

### 5. Young stars and infrared excess — 4 slides

**Learning goal:** connect star/disk/envelope structure to broadband emission without treating colors as definitive ages.

- Sketch the photosphere, disk and envelope as distinct components.
- Define infrared excess relative to a suitable photospheric expectation, accounting for extinction and normalization; ordinary stars also emit infrared light.
- Explain T Tauri stars in their pre-main-sequence context. Introduce classical versus weak-lined T Tauri terminology only to the depth supported by uploaded sources; do not equate every T Tauri star with a single photometric class.
- Provide a conceptual bridge to envelope-rich versus disk-dominated YSO candidates and the Class I/Class II terminology encountered in G09. Flag any classification detail not established by the two supplied sources.
- Explain why a longer-wavelength measurement can add information about circumstellar emission, but cannot uniquely separate structure, inclination and foreground extinction by itself.

**Visual:** schematic component SEDs and their sum, with an explicit “illustrative, not calibrated data” label.

**Checkpoint:** Why is “redder therefore younger” an unsafe inference for an individual source?

### 6. Classical Be stars and other look-alikes — 3 slides

**Learning goal:** understand why emission or infrared excess alone does not identify a YSO.

- Decode “B” as spectral type and “e” as emission-line notation. Contrast classical Be, Herbig Ae/Be and T Tauri stars.
- Explain accretion versus decretion using arrows showing the direction of mass flow. Classical Be gaseous disks can produce infrared continuum excess through gas processes; do not describe that excess as necessarily arising from warm dust.
- Briefly introduce evolved AGB stars and field-star contamination. A field star is a positional/population description, not a unique stellar evolutionary stage.

**Visual:** a comparison table with evolutionary context, circumstellar material, mass-flow direction where applicable, and why colors may confuse the populations. Cite the Be review only for claims it actually supports.

**Checkpoint:** Does the word “disk” by itself distinguish a young star from a classical Be star?

### 7. From diagrams to empirical rules — 3 slides

**Learning goal:** understand the logic and limits of classification prescriptions.

- Explain why physically motivated observables still need empirical calibration to define numerical selection boundaries. Separate physical reasoning from training/reference populations and operational choices.
- Show an error bar crossing a schematic boundary. Explain that a photometric uncertainty of 0.2 mag is a standard uncertainty expressed in magnitude units, not 0.2 times another standard deviation.
- Distinguish missing measurements, upper limits and reliable detections. Do not substitute a sensitivity limit and treat it as a measured color.
- Briefly show how distance can affect a magnitude cut even when a color remains unchanged; how blending can mix physically unrelated sources; and why a selected candidate is not automatically a physical clump member.

**Checkpoint:** Can a hard threshold give a definite algorithmic label while the physical interpretation remains uncertain?

### 8. Synthesis and return to Gutermuth — 2 slides

**Learning goal:** approach Appendix A with a consistent interpretation checklist.

Give one integrated schematic problem: three fictional sources, their colors, a reference locus, a reddening vector, uncertainty bars and an explicitly illustrative decision region. Ask what can and cannot be inferred about each. Include a reasoned answer, not just labels.

Finish with this reading checklist:

1. What is on each axis, and which direction means redder or brighter?
2. What physical components contribute to these bands?
3. Which population or contaminant is the rule intended to isolate?
4. Could foreground extinction move another population into the region?
5. Is this measured color or a dereddened color, and what assumptions entered?
6. Are all required bands reliable detections, and how close is the source to a boundary?
7. Is the numerical cutoff empirical, and which original source establishes it?
8. What does the resulting candidate label leave unproven?

## Presentation requirements

- Prefer explanatory figures, consistent axis labels, short worked examples and retrieval questions. Avoid walls of text and unexplained acronym lists.
- Use equations only when they clarify the concept; define every symbol. Deep understanding should come from cause and effect, not equation density.
- Explicitly label schematic figures and fictional numbers. Never make a teaching boundary look like a published prescription.
- Place short source references on relevant slides: OpenStax section or Be-review PDF page. Separate source-supported statements from instructional extrapolations.
- If sources do not support a requested specialist point, mark the gap rather than inventing a citation. Numerical G09/K&L reproduction is outside this two-source deck.
- End with a compact glossary and review questions if the slide budget permits. Optional appendix: full color-error derivation, flux units/Jy per beam, and detailed survey-specific rules; these require additional supplied notes or sources and should not displace the core concepts.
