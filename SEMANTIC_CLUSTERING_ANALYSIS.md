# Semantic Clustering Layout Extension: Deep Analysis

## Table of Contents

1. [Overview](#overview)
2. [Current Architecture Recap](#current-architecture-recap)
3. [Strategy 1: Per-Cluster Mask Approach](#strategy-1-per-cluster-mask-approach)
4. [Strategy 2: Biased Sampling Approach](#strategy-2-biased-sampling-approach)
5. [Tradeoff Comparison Matrix](#tradeoff-comparison-matrix)
6. [Integration Analysis With Existing Features](#integration-analysis-with-existing-features)
7. [Recommendation](#recommendation)
8. [Implementation Plan](#implementation-plan)

---

## Overview

The goal is to extend the `word_cloud` library so that semantically related words are
placed near each other on the canvas. Two strategies are evaluated:

| | Strategy 1: Per-Cluster Mask | Strategy 2: Biased Sampling |
|---|---|---|
| Core idea | Partition canvas into regions, confine each cluster to its region mask | Replace uniform random sampling with Gaussian-weighted sampling toward cluster anchors |
| Placement control | Hard boundaries (words cannot leave their region) | Soft boundaries (words gravitate toward anchors but can bleed) |
| Cython changes | None | Yes, new `.pyx` function or modification to existing one |

---

## Current Architecture Recap

The placement pipeline is a tight loop in `generate_from_frequencies()` (`wordcloud.py:488-553`):

```
for each (word, freq) sorted by descending frequency:
    compute font_size from freq + relative_scaling
    choose orientation (horizontal vs vertical)
    while font_size >= min_font_size:
        render word to get bounding box size
        result = occupancy.sample_position(box_h, box_w, random_state)   # <--- placement
        if result: break
        else: try other orientation, then shrink font
    draw word onto img_grey at (x, y)
    occupancy.update(img_array, x, y)                                    # <--- mark occupied
```

The key data flow:
- `IntegralOccupancyMap` (wordcloud.py:39-68) maintains a cumulative sum image
- `query_integral_image()` (query_integral_image.pyx:8-35) is pure Cython: it counts all
  free rectangles, picks one at **uniform random** (line 26: `random_state.randint(0, hits)`)
- After the loop, `self.layout_` stores the canonical 5-tuple per word
- **All renderers** (`to_image`, `to_svg`, `to_file`, `to_array`) only read `self.layout_`

---

## Strategy 1: Per-Cluster Mask Approach

### Mechanism

1. Accept clusters as `dict[str, int]` (word -> cluster_id) or `dict[int, list[str]]`
2. Partition canvas into K non-overlapping regions (one per cluster), sized proportionally
   to each cluster's total frequency weight
3. For each cluster, build a boolean mask where only that cluster's region is drawable
4. Process clusters in a defined order (e.g., largest-weight first), placing each cluster's
   words into the shared `img_grey` canvas using the existing placement loop but with a
   region-restricted occupancy map
5. Concatenate all per-cluster sub-layouts into `self.layout_`

### Detailed Walkthrough

```python
def _generate_clustered(self, frequencies):
    # 1. Group words by cluster
    by_cluster = defaultdict(dict)
    for word, freq in frequencies.items():
        cid = self.semantic_clusters.get(word, -1)
        by_cluster[cid][word] = freq

    # 2. Compute region allocation (proportional to total freq weight)
    cluster_weights = {cid: sum(fs.values()) for cid, fs in by_cluster.items()}
    region_masks = partition_canvas(self.height, self.width, cluster_weights, method=...)

    # 3. Shared canvas
    img_grey = Image.new("L", (self.width, self.height))
    draw = ImageDraw.Draw(img_grey)
    full_layout = []

    # 4. Place each cluster
    for cid in sorted(cluster_weights, key=cluster_weights.get, reverse=True):
        cluster_freqs = by_cluster[cid]
        region_mask = region_masks[cid]

        # Combine: blocked = (outside region) OR (already occupied by prior clusters)
        combined_mask = region_mask | (np.asarray(img_grey) > 0)
        occupancy = IntegralOccupancyMap(self.height, self.width, combined_mask)

        # Run placement loop for this cluster's words using existing logic
        sub_layout = self._place_words(cluster_freqs, occupancy, img_grey, draw, ...)
        full_layout.extend(sub_layout)

    self.layout_ = full_layout
    self.words_ = {w: f for d in by_cluster.values() for w, f in d.items()}
```

### Partitioning Methods

The `partition_canvas()` function needs to divide the canvas. Options:

**a) Grid partitioning**
- Simplest: divide into a rectangular grid, assign cells to clusters
- Weighted: assign more grid cells to larger clusters
- Pro: trivial to implement, fast
- Con: rigid rectangular regions, poor aesthetics for > 4 clusters

**b) Voronoi partitioning**
- Place K seed points (spaced proportionally), compute Voronoi diagram
- Each pixel belongs to the nearest seed
- Region area proportional to cluster weight by adjusting seed positions iteratively
  or using weighted Voronoi (power diagrams)
- Pro: organic shapes, good aesthetics
- Con: moderate implementation complexity, needs `scipy.spatial.Voronoi` or manual impl

**c) Circle-packing**
- Assign each cluster a circle with area proportional to weight
- Pack circles on canvas, each circle becomes the mask
- Pro: very intuitive visual grouping
- Con: wasted rectangular space between circles; fewer words fit overall

**d) Treemap partitioning**
- Squarified treemap algorithm divides the rectangle into sub-rectangles proportional
  to weight
- Pro: no wasted space, well-studied algorithm
- Con: all boundaries are axis-aligned, potentially boxy

### Strengths

- **Zero Cython changes**: works entirely in Python, no `.pyx` modifications, no rebuild
  needed. The existing `query_integral_image()` is reused as-is.
- **Familiar mask semantics**: the mask mechanism is already well-understood, tested, and
  documented (see `test_mask()` in test/test_wordcloud.py:236-256). Users already know
  how masks work.
- **Deterministic region assignment**: every word from cluster K is guaranteed to be
  inside region K. Easy to verify, easy to debug.
- **Simple mental model**: "divide and conquer" -- each cluster gets its own sub-canvas.
- **Compatible with user-provided masks**: if `self.mask` is also set, region masks are
  AND'd with the user mask, confining clusters within both the user shape and their region.

### Weaknesses

- **Hard boundaries create visual seams**: the border between cluster A and cluster B is
  a hard line. No word can cross it. This can create visible gaps or unnatural-looking
  gutters between regions, especially if cluster sizes don't perfectly fill their regions.
- **Space inefficiency**: if cluster A's region is 30% of the canvas but it only has
  enough words to fill 60% of that, the remaining 40% is wasted -- no other cluster can
  use it. The original wordcloud packs greedily into all available space, achieving higher
  fill rates.
- **Font size discontinuity**: font sizes are computed relative to the first word in each
  cluster's sub-run. The largest word in a small cluster might get the same font size as
  the largest word in a big cluster, breaking the global frequency-to-size proportionality
  that users expect. Fixing this requires normalizing frequencies globally before splitting
  into clusters, and passing `max_font_size` explicitly to each sub-run.
- **Processing order matters**: clusters placed first get "cleaner" regions. Later clusters
  must work around already-drawn words (from prior clusters that bled to region boundaries).
  This creates subtle ordering effects.
- **`repeat=True` complications**: padding repeated words (wordcloud.py:478-486) must stay
  within the same cluster, requiring per-cluster repeat logic.

---

## Strategy 2: Biased Sampling Approach

### Mechanism

1. Accept clusters as `dict[str, int]` (word -> cluster_id)
2. Compute K anchor points on the canvas (one per cluster), spaced to reflect cluster
   relationships or simply evenly distributed
3. Modify the position sampling step so that instead of uniform random selection among
   free slots, slots closer to the current word's cluster anchor are exponentially more
   likely to be chosen
4. The rest of the pipeline (`font_size` computation, orientation, occupancy update)
   remains unchanged

### Cython Implementation

The current `query_integral_image()` (query_integral_image.pyx:8-35) works in two passes:
1. **Count pass** (lines 16-21): count all free positions (`hits`)
2. **Select pass** (lines 26-35): pick the `goal`-th free position uniformly

For biased sampling, we need a new function or a modified version:

```cython
# query_integral_image.pyx -- new function

def query_integral_image_biased(
    unsigned int[:,:] integral_image,
    int size_x, int size_y,
    int anchor_x, int anchor_y,
    double sigma,
    random_state
):
    cdef int x = integral_image.shape[0]
    cdef int y = integral_image.shape[1]
    cdef int area, i, j
    cdef double total_weight = 0.0
    cdef double weight, cumulative, target
    cdef double dx, dy

    # Pass 1: compute total weight of free positions (Gaussian-weighted)
    for i in range(x - size_x):
        for j in range(y - size_y):
            area = integral_image[i, j] + integral_image[i + size_x, j + size_y]
            area -= integral_image[i + size_x, j] + integral_image[i, j + size_y]
            if not area:
                dx = (i + size_x / 2.0) - anchor_x
                dy = (j + size_y / 2.0) - anchor_y
                weight = exp(-(dx*dx + dy*dy) / (2.0 * sigma * sigma))
                total_weight += weight

    if total_weight == 0.0:
        return None

    # Pass 2: weighted random selection
    target = random_state.random() * total_weight
    cumulative = 0.0
    for i in range(x - size_x):
        for j in range(y - size_y):
            area = integral_image[i, j] + integral_image[i + size_x, j + size_y]
            area -= integral_image[i + size_x, j] + integral_image[i, j + size_y]
            if not area:
                dx = (i + size_x / 2.0) - anchor_x
                dy = (j + size_y / 2.0) - anchor_y
                weight = exp(-(dx*dx + dy*dy) / (2.0 * sigma * sigma))
                cumulative += weight
                if cumulative >= target:
                    return i, j
```

### Integration Into the Placement Loop

Changes to `wordcloud.py`:

```python
# In generate_from_frequencies(), line ~514:
if self.semantic_clusters is not None:
    cid = self.semantic_clusters.get(word, -1)
    anchor = self._cluster_anchors[cid]
    result = occupancy.sample_position_biased(
        box_size[3] + self.margin,
        box_size[2] + self.margin,
        anchor[0], anchor[1],
        self._cluster_sigma,
        random_state
    )
else:
    result = occupancy.sample_position(
        box_size[3] + self.margin,
        box_size[2] + self.margin,
        random_state
    )
```

### Anchor Computation

Cluster anchors can be placed using:

**a) Even spacing on canvas**
- Distribute K points in a grid or circular pattern
- Simple, works well for small K (2-6 clusters)
- No knowledge of inter-cluster relationships

**b) Force-directed placement**
- If inter-cluster similarity scores are available, use a simple force-directed
  layout: similar clusters get anchors closer together
- More visually meaningful; preserves "meta-structure"
- Requires a few iterations of repulsion/attraction simulation

**c) PCA/MDS of cluster centroids**
- If cluster embeddings are available, project to 2D using PCA or MDS
- Map the 2D coordinates onto the canvas rectangle
- Preserves semantic relationships naturally

### Sigma (spread) Parameter

`sigma` controls how tightly words cluster around their anchor:
- Small sigma: tight clusters with gaps between them (approaches Strategy 1 behavior)
- Large sigma: loose clustering, words spread across more of the canvas
- Infinite sigma: degenerates to uniform random (original behavior)

A reasonable default: `sigma = max(width, height) / (2 * sqrt(K))`, giving each cluster
roughly `1/K` of the canvas worth of "gravity well".

### Strengths

- **Soft, organic boundaries**: clusters bleed into each other naturally. No hard seams
  or gutters. The visual result is more aesthetically pleasing and closer to how humans
  perceive semantic clusters.
- **No wasted space**: the entire canvas is available to every word. If a cluster's anchor
  region fills up, its remaining words naturally overflow to nearby free space. The global
  fill rate remains as high as the original wordcloud.
- **Single placement loop**: the existing `generate_from_frequencies()` loop is modified
  minimally. No need for per-cluster sub-runs, no ordering effects between clusters.
  Global frequency-to-size proportionality is preserved automatically.
- **Tunable clustering tightness**: the `sigma` parameter gives users direct control
  over how strongly words cluster. This is not possible with Strategy 1's hard boundaries.
- **Graceful degradation**: with no clusters (`semantic_clusters=None`) or infinite sigma,
  behavior is identical to the original wordcloud. No behavioral change for existing users.
- **Preserves inter-cluster layout**: if anchors are placed using similarity-aware
  methods, the spatial arrangement of clusters on the canvas reflects their semantic
  relationships (e.g., "technology" cluster near "science" cluster, both far from "sports").

### Weaknesses

- **Requires Cython changes**: a new `.pyx` function must be added or the existing one
  modified. This means:
  - Contributors need Cython installed to build from source (`pyproject.toml:3`: already
    lists `Cython>=0.29.33` as a build dependency, so this is NOT a new dependency)
  - The CI wheel-building pipeline (`build_and_publish.yml`) builds Cython extensions via
    `cibuildwheel` -- new `.pyx` files are automatically picked up if listed in `setup.py`
  - However, any Cython bug will be harder to debug than pure Python
- **Performance overhead**: the biased sampling function computes `exp(-dist²/2σ²)` for
  every free position in every pass. For a 400x200 canvas (80,000 pixels), this is
  significant. Mitigation strategies:
  - Precompute a weight grid (one `exp()` per pixel, reused across all words in a cluster)
  - Use a coarser grid for sampling, then fine-tune
  - Use a lookup table for the Gaussian
  - The two-pass structure (count + select) is inherently O(W*H) per word, same as the
    original -- the constant factor increases by ~2-3x due to floating-point weight
    accumulation
- **Non-determinism sensitivity**: floating-point weight accumulation can cause subtle
  cross-platform differences. The original uses integer counting, which is exact.
  Mitigation: use `double` precision consistently, which Cython handles well.
- **Harder to test/verify**: with Strategy 1, a word is either inside its region or not
  (binary check). With Strategy 2, clustering is probabilistic -- a word *might* end up
  far from its anchor. Tests must use statistical assertions (e.g., "mean distance of
  cluster K words to anchor K should be less than X").
- **Sigma tuning burden**: users must choose (or accept a default) `sigma`. A poor choice
  leads to either too-tight clusters (with gaps) or barely-visible clustering.

---

## Tradeoff Comparison Matrix

| Dimension | Strategy 1 (Per-Cluster Mask) | Strategy 2 (Biased Sampling) |
|---|---|---|
| **Visual quality** | Hard boundaries, potential gaps between regions. Visible seams. | Soft boundaries, organic blending. More natural look. |
| **Space efficiency** | Lower -- each cluster can only use its allocated region. Unused region space is wasted. | Same as original -- entire canvas available. Graceful overflow. |
| **Font size consistency** | Requires careful global normalization. Each sub-run can diverge. | Naturally consistent -- single placement loop with global frequency ordering. |
| **Code invasiveness** | Python only. New module + branching in `generate_from_frequencies()`. ~150-250 lines new code. | Cython + Python. New `.pyx` function + modified placement loop. ~100-150 lines new Cython + ~80 lines Python. |
| **Cython dependency** | None (reuses existing function as-is). | Adds new function; existing build infra handles it, but `.pyx` authoring is more specialized. |
| **Build/CI impact** | Zero -- no changes to `setup.py`, `pyproject.toml`, or wheel matrix. | Minimal -- add new `.pyx` to `cythonize()` call in `setup.py`. CI already builds Cython. |
| **Testing** | Deterministic: "is word W inside region R?" is a boolean check. | Probabilistic: "is mean distance of cluster K words to anchor K below threshold?" Statistical, may need larger `N` or fixed seeds. |
| **User mask compatibility** | Straightforward: AND region mask with user mask. | Works naturally: user mask blocks positions globally, biased sampling picks from remaining free positions near anchor. |
| **`repeat=True`** | Complex: must repeat within each cluster's sub-run independently. | Simple: repeated words get the same cluster assignment, placed normally. |
| **`relative_scaling`** | Applied per cluster sub-run, may produce discontinuities between clusters. Font size resets at each cluster boundary. | Applied globally as normal. No discontinuities. |
| **`recolor()` compatibility** | Full compatibility -- `layout_` format unchanged. | Full compatibility -- `layout_` format unchanged. |
| **`to_image()` / `to_svg()`** | Full compatibility -- only reads `layout_`. | Full compatibility -- only reads `layout_`. |
| **`ImageColorGenerator`** | Full compatibility. | Full compatibility. |
| **`color_func`** | Full compatibility + natural extension for per-cluster coloring. | Full compatibility + natural extension for per-cluster coloring. |
| **Contour drawing** | Compatible -- contour drawn over final composited image. | Compatible -- single image, same contour logic. |
| **Performance** | Slightly faster per placement (no weight computation) but runs K separate loops. Initialization overhead for K occupancy maps. | Slightly slower per placement (~2-3x constant factor for weight computation) but single loop. No per-cluster initialization. |
| **Debugging** | Easy: visualize each region mask independently. | Harder: must visualize weight heatmaps to understand placement bias. |
| **Cluster count scalability** | Degrades for large K (>8): regions become tiny, font sizes shrink to fit, many words can't be placed. | Handles large K better: soft boundaries allow overlap when regions would be too small. |
| **Determinism (`random_state`)** | Fully deterministic if cluster processing order is fixed. | Fully deterministic with double precision. Cross-platform reproducibility depends on float behavior (practically identical). |

---

## Integration Analysis With Existing Features

### 1. User-provided `mask` (wordcloud.py:176-183, 426-433)

**Strategy 1:**
The user mask defines the overall drawable area. Each cluster's region mask is AND'd
with the user mask: `effective_mask = region_mask & user_boolean_mask`. This means if
the user provides an Alice-shaped mask, clusters are confined to sub-regions *within*
the Alice shape. Implementation is clean -- `_get_bolean_mask()` (wordcloud.py:1023)
is called once on the user mask, then each region mask is intersected.

Risk: if the user mask is non-convex (e.g., a doughnut shape), some cluster regions
may get tiny or disconnected fragments, leaving words unable to fit.

**Strategy 2:**
The user mask feeds into `IntegralOccupancyMap` as normal (wordcloud.py:426-428).
Biased sampling operates on free positions *within* the mask -- positions outside the
mask are blocked regardless of their distance to anchors. Clean integration, no special
handling needed. Anchors should ideally be placed within the mask bounds (compute
bounding box of mask's free region and place anchors there).

**Verdict:** Both integrate cleanly. Strategy 2 is slightly more robust for non-convex masks.

---

### 2. `contour_width` / `contour_color` (wordcloud.py:1037-1065)

**Both Strategies:**
`_draw_contour()` operates on the final rendered `img` returned by `to_image()`. It uses
`self.mask` (the user-provided mask, not region masks). Since neither strategy changes
`to_image()` or `self.mask` (Strategy 1 uses temporary masks internally but restores the
original), contour drawing is unaffected.

**Verdict:** No impact for either strategy.

---

### 3. `scale` parameter (wordcloud.py:192-194, 659-670)

**Both Strategies:**
`scale` only affects rendering (`to_image()` multiplies positions and font sizes by
`self.scale`). Layout is computed at 1x and scaled at render time. Since both strategies
produce the same `layout_` tuple format, `scale` works identically.

**Verdict:** No impact for either strategy.

---

### 4. `prefer_horizontal` (wordcloud.py:497-500)

**Strategy 1:**
Orientation is chosen per-word inside each cluster's sub-run. Works normally, but in
narrow/tall region partitions, horizontal words may fail to fit more often, causing more
vertical fallbacks within those regions. This is a natural consequence of smaller regions,
not a bug.

**Strategy 2:**
Orientation is chosen in the single global loop. No change in behavior -- if a word's
preferred position (near its anchor) is in a narrow corridor, it may retry with the
other orientation, same as today.

**Verdict:** Both work, but Strategy 1 may produce more orientation imbalance in
non-square regions.

---

### 5. `relative_scaling` (wordcloud.py:221-228, 493-496)

**Strategy 1 (CRITICAL ISSUE):**
`relative_scaling` computes each word's font size relative to the *previous* word's
frequency: `font_size = int(round((rs * (freq / last_freq) + (1 - rs)) * font_size))`.
When processing cluster A then cluster B, the first word of cluster B starts with
`last_freq` from cluster A's last word. This creates a discontinuity.

Fix: reset `last_freq` and `font_size` at each cluster boundary using the global max,
or pre-compute all font sizes globally before splitting into clusters.

**Strategy 2:**
Single loop, words processed in global frequency order. `relative_scaling` works
exactly as designed -- no discontinuities.

**Verdict:** Strategy 2 preserves `relative_scaling` naturally. Strategy 1 needs
explicit correction.

---

### 6. `repeat=True` (wordcloud.py:268-269, 478-486)

**Strategy 1 (COMPLEX):**
Repeat padding duplicates the word list with exponentially decayed frequencies. If
repeat is enabled, the padding loop must run *per cluster* so that repeated words
stay in their cluster's region. But `max_words` is a global limit -- how to divide
it across clusters? Proportional to cluster size? This adds significant complexity.

**Strategy 2:**
Repeat padding runs once globally (wordcloud.py:478-486). Each repeated copy of a
word carries the same `semantic_clusters` assignment as the original. The single
placement loop places them near their anchor naturally. No special handling needed.

**Verdict:** Strategy 2 handles `repeat` trivially. Strategy 1 requires careful
per-cluster repeat logic.

---

### 7. `max_font_size` auto-detection (wordcloud.py:447-470)

**Strategy 1 (GOTCHA):**
Auto-detection recurses: `self.generate_from_frequencies(dict(frequencies[:2]),
max_font_size=self.height)`. If clustering is active during this probe call, it would
try to partition the canvas for just 2 words, which is wasteful. The probe call must
bypass clustering (pass a flag or detect the probe context).

**Strategy 2:**
The probe call happens before the placement loop, using the full canvas. Then the
main loop runs with biased sampling. No interaction with anchor computation. Clean.

**Verdict:** Strategy 1 needs to guard the auto-detection recursion. Strategy 2 is
unaffected.

---

### 8. `recolor()` (wordcloud.py:674-714)

**Both Strategies:**
`recolor()` iterates over `self.layout_` and applies `color_func(word=..., position=..., ...)`.
Since both strategies produce identical `layout_` tuple format, `recolor()` works unchanged.
This is also the natural entry point for cluster-aware recoloring:

```python
cluster_color_func = ClusterColorFunc(semantic_clusters, colormap_per_cluster)
wc.recolor(color_func=cluster_color_func)
```

**Verdict:** Identical for both. Full compatibility.

---

### 9. `to_svg()` (wordcloud.py:775-1021)

**Both Strategies:**
`to_svg()` iterates over `self.layout_` identically to `to_image()`. Neither strategy
changes the tuple format. SVG output works unchanged.

Potential enhancement for both: add `<g>` group elements per cluster in SVG output,
enabling cluster-level CSS styling. This is an additive feature, not a compatibility concern.

**Verdict:** No impact for either strategy.

---

### 10. CLI (`wordcloud_cli.py`, `__main__.py`)

**Both Strategies:**
The CLI constructs `WordCloud(**args)` and calls `.generate(text)`. To expose clustering
via CLI, new arguments would be needed:

```
--clusters FILE    JSON file mapping words to cluster IDs
--cluster_layout   voronoi|grid|treemap (Strategy 1) or sigma value (Strategy 2)
```

Both strategies integrate identically at the CLI level -- the difference is only in which
`__init__` parameters are passed through.

**Verdict:** Identical integration effort.

---

### 11. `ImageColorGenerator` (color_from_image.py:5-58)

**Both Strategies:**
`ImageColorGenerator` uses word position to sample colors from a reference image.
Since both strategies produce positions within the same canvas dimensions,
`ImageColorGenerator` works unchanged. However, with clustering, users might
prefer cluster-based coloring over image-based coloring. This is a user choice,
not a compatibility issue.

**Verdict:** No impact for either strategy.

---

### 12. `generate_from_text()` / `process_text()` (wordcloud.py:559-626)

**Both Strategies:**
`generate_from_text()` calls `process_text()` (tokenization) then
`generate_from_frequencies()`. Clustering doesn't affect tokenization.
The cluster assignment (`word -> cluster_id`) must handle the same tokens that
`process_text()` produces, including bigrams (e.g., `"thank you"`),
case-normalized forms, and plural-merged forms.

**Verdict:** Both strategies need the same token-matching logic. No difference.

---

## Recommendation

**Go with Strategy 2 (Biased Sampling)** as the primary implementation.

### Rationale

1. **Visual quality is the whole point.** Users want semantic clustering for visual
   communication -- the soft, organic boundaries of Strategy 2 produce significantly
   better output. Hard seams from Strategy 1 can make the result look like K separate
   word clouds glued together rather than one cohesive visualization.

2. **Integration is cleaner.** Strategy 2 preserves the single-loop architecture, which
   means `relative_scaling`, `repeat`, `max_font_size` auto-detection, and global
   frequency-to-size proportionality all work without special-case fixes. Strategy 1
   requires corrections for each of these.

3. **The Cython cost is low.** The project already depends on Cython for builds
   (`pyproject.toml:3`), already has a `.pyx` file, and CI already builds Cython
   extensions across all platforms. Adding a sibling function to the existing `.pyx`
   file is incremental, not a new infrastructure burden.

4. **Space efficiency.** Strategy 2 doesn't waste canvas space on under-filled regions.
   The fill rate stays as high as the original wordcloud.

5. **Tunable via sigma.** Users get a knob (`sigma` / `cluster_tightness`) that
   smoothly interpolates between "original wordcloud" (sigma=inf) and "tight clusters"
   (small sigma). Strategy 1 offers only the hard-boundary extreme.

6. **Better for large K.** With 10+ clusters, Strategy 1's regions become too small for
   large words. Strategy 2 handles this gracefully through soft overlap.

### When Strategy 1 Still Makes Sense

Strategy 1 (per-cluster mask) can be offered as an **alternative layout mode** for users
who want:
- Guaranteed cluster separation (no bleed between clusters)
- Simpler pure-Python implementation (no Cython authoring)
- Easier debugging / explainability

This can be a future addition. The `cluster_layout='mask'` vs `cluster_layout='biased'`
parameter would select between them.

---

## Implementation Plan

### Phase 1: Core Infrastructure (Foundation)

**1.1 Create `wordcloud/semantic_layout.py`**
- `compute_cluster_anchors(width, height, cluster_weights, random_state)`:
  Places K anchor points on the canvas, area-weighted. Start with simple even-spacing;
  can later support force-directed or MDS-based placement.
- `ClusterColorFunc(word_to_cluster, cluster_colors=None, colormap='tab10')`:
  Callable that maps `word -> cluster_id -> color`. Uses `get_single_color_func()`
  per cluster to produce varied shades within each cluster.
- `compute_sigma(width, height, n_clusters)`:
  Default sigma heuristic: `max(width, height) / (2 * sqrt(n_clusters))`
- No external dependencies beyond numpy and matplotlib (already required).

**1.2 Add `query_integral_image_biased()` to `query_integral_image.pyx`**
- New function alongside existing `query_integral_image()` (no modification to original).
- Accepts additional parameters: `anchor_x`, `anchor_y`, `sigma`.
- Two-pass weighted selection using Gaussian distance weighting.
- Performance optimization: precompute row-level partial sums where possible; use
  `libc.math.exp` for fast exponentiation in Cython.
- Update `setup.py` only if a separate `.pyx` file is created (not needed if added
  to existing file).

**1.3 Extend `IntegralOccupancyMap`**
- Add `sample_position_biased(size_x, size_y, anchor_x, anchor_y, sigma, random_state)`
  method that calls `query_integral_image_biased()`.
- Existing `sample_position()` remains unchanged.

### Phase 2: WordCloud Integration

**2.1 Extend `WordCloud.__init__()`**
New parameters:
- `semantic_clusters`: `dict[str, int]` or `None` (default: `None`)
  Maps words to cluster IDs. When set, enables clustered layout.
- `cluster_sigma`: `float` or `'auto'` (default: `'auto'`)
  Controls clustering tightness. `'auto'` uses the heuristic from 1.1.
- `cluster_anchors`: `dict[int, tuple[int, int]]` or `None` (default: `None`)
  Optional manual anchor positions. If `None`, computed automatically.
- `cluster_colors`: `dict[int, str]` or `None` (default: `None`)
  Optional per-cluster base colors. If `None`, uses `colormap` for cluster coloring.

**2.2 Modify `generate_from_frequencies()`**
- After frequency normalization (line 418) and before the placement loop (line 488):
  - If `self.semantic_clusters is not None`:
    - Compute/validate anchors
    - Compute effective sigma
    - Store `_cluster_anchors` and `_cluster_sigma` on self
  - Within the placement loop, at position sampling (line 514):
    - Look up current word's cluster_id
    - Call `occupancy.sample_position_biased(...)` instead of `occupancy.sample_position(...)`
  - Keep the existing codepath untouched when `semantic_clusters is None` (zero behavioral
    change for existing users)

**2.3 Auto-apply cluster coloring**
- If `semantic_clusters` is set and no explicit `color_func` was provided:
  - Override `self.color_func` with `ClusterColorFunc(semantic_clusters, ...)`
  - Users can still override with their own `color_func` or call `recolor()`

### Phase 3: Expose and Document

**3.1 Update `__init__.py`**
- Export `ClusterColorFunc` from `wordcloud.semantic_layout`
- No other public API changes needed (the feature is activated via `WordCloud` constructor
  params)

**3.2 CLI integration (`wordcloud_cli.py`)**
- Add `--clusters FILE` argument: reads JSON file `{"word": cluster_id, ...}`
- Add `--cluster_sigma FLOAT` argument
- Wire through to `WordCloud(**args)`

**3.3 Example script: `examples/semantic_clusters.py`**
- Demonstrates:
  - Manual cluster assignment (dict)
  - Auto coloring by cluster
  - Adjusting sigma for tighter/looser clustering
  - Combining with mask
- Uses a well-known text (e.g., constitution.txt) with hand-labeled clusters

### Phase 4: Testing

**4.1 Unit tests (`test/test_wordcloud.py`)**

```python
def test_semantic_clusters_basic():
    """Words with clusters should be placed near their anchors."""
    clusters = {"better": 0, "than": 0, "ugly": 0,
                "idea": 1, "implementation": 1, "explain": 1}
    wc = WordCloud(semantic_clusters=clusters, random_state=42, width=400, height=200)
    wc.generate(THIS)
    # Verify layout was generated
    assert len(wc.layout_) > 0
    # Verify words_ is set
    assert len(wc.words_) > 0

def test_semantic_clusters_spatial():
    """Words in same cluster should be closer to each other than to other clusters."""
    clusters = {... large enough set ...}
    wc = WordCloud(semantic_clusters=clusters, random_state=42)
    wc.generate(text)
    # Compute mean position per cluster
    # Assert intra-cluster distance < inter-cluster distance

def test_semantic_clusters_none_unchanged():
    """With semantic_clusters=None, behavior is identical to original."""
    wc1 = WordCloud(random_state=42)
    wc1.generate(THIS)
    wc2 = WordCloud(semantic_clusters=None, random_state=42)
    wc2.generate(THIS)
    assert_array_equal(wc1.to_array(), wc2.to_array())

def test_semantic_clusters_with_mask():
    """Clusters should work with a user-provided mask."""
    mask = np.zeros((200, 400), dtype=int)
    mask[50:150, 50:350] = 0  # drawable region
    mask[:50, :] = 255        # blocked
    clusters = {"word1": 0, "word2": 1}
    wc = WordCloud(mask=mask, semantic_clusters=clusters, random_state=42)
    wc.generate(text)
    # All positions should be within mask bounds

def test_semantic_clusters_repeat():
    """repeat=True should work with clusters."""
    clusters = {"some": 0, "short": 0, "text": 1}
    wc = WordCloud(semantic_clusters=clusters, repeat=True, max_words=50,
                   stopwords=[], random_state=42)
    wc.generate("Some short text")
    assert len(wc.layout_) > 3

def test_semantic_clusters_recolor():
    """recolor() should work on clustered layouts."""
    clusters = {"better": 0, "idea": 1}
    wc = WordCloud(semantic_clusters=clusters, random_state=42)
    wc.generate(THIS)
    wc.recolor(colormap="plasma")
    # Should not raise

def test_semantic_clusters_svg():
    """SVG export should work with clustered layouts."""
    clusters = {"better": 0, "idea": 1}
    wc = WordCloud(semantic_clusters=clusters, random_state=42)
    wc.generate(THIS)
    svg = wc.to_svg()
    ET.fromstring(svg)  # Should be valid XML

def test_cluster_color_func():
    """ClusterColorFunc should assign consistent colors per cluster."""
    from wordcloud.semantic_layout import ClusterColorFunc
    ccf = ClusterColorFunc({"word1": 0, "word2": 0, "word3": 1})
    c1 = ccf("word1", font_size=20, position=(0,0), orientation=None, random_state=Random(42))
    c2 = ccf("word2", font_size=15, position=(10,10), orientation=None, random_state=Random(42))
    c3 = ccf("word3", font_size=20, position=(0,0), orientation=None, random_state=Random(42))
    # word1 and word2 same cluster -> same hue family
    # word3 different cluster -> different hue
```

**4.2 Performance benchmarks (not in CI, manual)**
- Compare generation time for 200-word clouds with and without clustering
- Target: <2x slowdown from biased sampling

### Phase 5: Future Enhancements (Out of Initial Scope)

- Strategy 1 (mask-based) as alternative `cluster_layout='mask'` mode
- Built-in clustering via optional `sentence-transformers` dependency
- SVG `<g>` groups per cluster for interactive web visualizations
- Force-directed anchor placement using inter-cluster similarity
- Cluster labels/titles drawn at anchor positions
- Animated transitions between clustered and unclustered layouts

---

## File Change Summary

| File | Change Type | Description |
|---|---|---|
| `wordcloud/semantic_layout.py` | **NEW** | Anchor computation, `ClusterColorFunc`, sigma heuristic |
| `wordcloud/query_integral_image.pyx` | **MODIFY** | Add `query_integral_image_biased()` function |
| `wordcloud/wordcloud.py` | **MODIFY** | New `__init__` params, branching in placement loop |
| `wordcloud/__init__.py` | **MODIFY** | Export `ClusterColorFunc` |
| `wordcloud/wordcloud_cli.py` | **MODIFY** | Add `--clusters`, `--cluster_sigma` CLI args |
| `test/test_wordcloud.py` | **MODIFY** | Add cluster-related test cases |
| `examples/semantic_clusters.py` | **NEW** | Example demonstrating the feature |
| `setup.py` | **NO CHANGE** | `cythonize("wordcloud/query_integral_image.pyx")` already covers new function in same file |
