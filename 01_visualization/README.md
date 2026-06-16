# 01 · Visualization (Tableau)

An interactive dashboard for **market exploration**: where are the underserved, high-success corners of the Steam catalog, and how does a given community tag reshape the competitive picture?

> **Live dashboard:** [Dashboard](https://public.tableau.com/views/steam_diagnostic/Dashboard?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)
> **Workbook:** `steam_diagnostic.twbx`

## What it shows

The dashboard is driven by a **community-tag selector**. Choosing a tag re-computes every panel around games that carry it, so the view answers "what does the landscape look like *for this kind of game*?" rather than showing one fixed summary.

- **Market-opportunity quadrant** — release volume vs. breakthrough rate. The interesting region is high-success / low-competition: micro-niches where relatively few games compete but a healthy share break through.
- **Category success baseline** — breakthrough rates by developer-set category, the metadata reference point.
- **Category × genre synergy heatmap** — which metadata combinations over- or under-perform. Sparse cells (too few games) are suppressed so noise isn't read as signal.

## How to read the numbers

Every success rate in this dashboard is a **conditional probability** — P(reaches ≥500 reviews | this category, this genre, this tag) — not an unconditional population rate. A cell showing 70% means "of games carrying this specific metadata combination, 70% cleared the breakthrough bar," not "70% of all games succeed." Losing sight of the conditioning is the easiest way to misread the heatmap or the quadrant as showing more extreme effects than they do.

That same conditioning is why some combinations that clearly exist in the underlying data simply don't appear on screen: each visual enforces a **minimum sample size** before a point is allowed to render, since a combination with 3 games and 2 successes would otherwise post a 67% rate that's mostly noise.

- **Market-opportunity quadrant** — requires **N ≥ 100**. Both axes (volume and breakthrough rate) need to be stable before a "low-competition, high-success micro-niche" claim is trustworthy, so this view carries the strictest cutoff.
- **Baseline category success** — requires **N ≥ 200**. Categories are coarser and far more populous than genre/tag intersections, so the view can afford the tightest threshold without emptying out.
- **Category × genre synergy heatmap** — requires **N ≥ 30**. The lowest of the three, deliberately: proportions are the most sample-sensitive statistic here, so a stricter floor would be preferable on paper, but the heatmap has many more cells to fill than the other two views, and pushing N higher starts hollowing it out with blanks. N=30 is the point that filters the worst noise without gutting the visual.

One more wrinkle, separate from sample size: the **market-opportunity quadrant** draws every genre that clears N ≥ 100, however many that turns out to be, while **baseline category success** and the **synergy heatmap** are capped at the **top 10 most common categories/genres**, regardless of how many would otherwise qualify. That cap isn't statistical — it's a layout constraint. A bar chart or heatmap built for ten rows starts cramming and clipping labels past that point, and left unbounded, a heavily-clicked tag would blow past the cap while a rare one would leave the view nearly empty and badly proportioned next to the dashboard's other panels. The quadrant doesn't hit this problem since a scatter plot doesn't need a fixed number of rows or columns to stay legible, so it was left uncapped.

## Genre exclusions

Two genres, **Early Access** and **Free To Play**, are filtered out of every genre-based view in this dashboard. Both would distort the breakthrough-rate metric for reasons unrelated to a game's actual reception:

- **Early Access** titles can sit in that state for years, accumulating reviews the entire time. Their review count reflects how long they've been left open for feedback as much as how well-received they are, making the metric noisy and not comparable to a normally-launched title.
- **Free To Play** games have no cost barrier, so they naturally draw a far larger player base and review volume than a comparably successful paid game. Counting them under the same ≥500-review bar would inflate their apparent success rate for reasons that have nothing to do with quality.

Both would corrupt the comparison this dashboard exists to make, so they're excluded outright rather than left in and caveated.
## Screenshots

| Default | Filtered: a content tag | Filtered: a mood tag |
|---|---|---|
| ![main](screenshots/dashboard_main.png) | ![adventure](screenshots/dashboard_filtered_adventure.png) | ![relaxing](screenshots/dashboard_filtered_relaxing.png) |

## Relationship to the modeling tracks

This is the **exploratory** lens. The same "breakthrough = ≥ 500 reviews" definition used by the ML and DL models is what the dashboard's success rates are built on, so what you discover here (e.g., a promising tag/genre pocket) maps directly onto the hypotheses the models test.
