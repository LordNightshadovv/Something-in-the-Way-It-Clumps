# Why the old WISE blend rule fails, and what to do

An interactive explainer. It shows the same 12″ patch of sky as seen by UKIDSS (2 μm, sharp and deep), GLIMPSE (3.6 μm, medium) and WISE (3.4 μm, blurry), in three scenarios. For each scenario it compares three ways of deciding whether a WISE source is blended:

1. **Current rule:** count the UKIDSS stars inside the 5″ circle.
2. **Brightness share using UKIDSS** (2 μm).
3. **Brightness share using GLIMPSE** (3.6 μm).

It also shows the true share of the WISE light coming from our star.

## Open it in your browser

1. In Finder, open this folder.
2. Double-click `index.html`. Or, in your browser, choose **File → Open File…** and select `index.html`.
3. Click the three scenario buttons at the top.

There's nothing to install and no server is needed. Use a recent version of Chrome, Safari, Firefox or Edge, with JavaScript enabled (it's on by default). The page follows your system's light or dark mode.

Open `index.html`, not the `.fragment.html` file. The fragment has no page styling of its own, so it looks unstyled when opened directly.

## The three scenarios

| Button | What it shows |
|---|---|
| 1. Faint UKIDSS neighbours | The situation in most held-back groups. UKIDSS sees three faint stars near ours, and GLIMPSE doesn't detect them. The star-count rule rejects the match even though about 97% of the WISE light is ours |
| 2. Real blend | A neighbour about as bright as our star. Every rule rejects it, which is correct |
| 3. Dusty young star | Our star is faint at 2 μm but bright at 3.6 μm. A brightness rule based on UKIDSS would wrongly reject it (14% share), while GLIMPSE gets it right (86%). This is why the brightness check must use GLIMPSE, not UKIDSS |

## Files

- `index.html`: the standalone page to open.
- `wise-blend-scenarios.fragment.html`: the editable source, the same code that was shown in the Claude conversation of 22 October 2026. `index.html` contains this fragment unchanged, wrapped in page styling.
- `Screenshot …png`: earlier reference screenshots, left unchanged.
- `README.md`: this file.

## Editing

The fragment is plain HTML, SVG and JavaScript. The star positions and brightnesses are in the `S` array near the top of the `<script>`:
- `x`, `y`: position in arcseconds.
- `k`: brightness at 2 μm.
- `f`: brightness at 3.6 μm.
- `t:1`: marks our star.

`GL` is the GLIMPSE detection limit. After editing the fragment, rebuild `index.html` by replacing everything between `<main>` and `</main>` with the new fragment.

## Meaning and limitations

The stars are **made-up examples**, chosen to make each situation clear. They are not measurements from our data.

The 50% keep/reject line shown on the page is for illustration only. The policy's experimental thresholds and caveats are in `Policies/positional_crossmatch_policies_v2.md` §8.

Since this explainer was made, the project's thinking has moved on in a few ways (see policy v2 and `Reviews/2026-10-22_claude_matching_debate_conclusions.md`):
- **Missing from the GLIMPSE Catalog doesn't mean faint.** The Catalog drops close neighbours and stars near saturated sources. The proxy therefore counts neighbours from the GLIMPSE Archive.
- **It's a proxy, not a measurement.** The brightness share is a catalogue-based "neighbour-flux dominance proxy", not a measured share of the WISE light.
- **The GLIMPSE-based rule is experimental**, still under test.
