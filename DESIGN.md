# FairPlay Studio - Design System (`DESIGN.md`)

## Concept Card

```text
Idea:        Forensic broadsheet for online chess integrity: official moderation ledgers, live opponent audits, and documented cheating cases in one matte-obsidian workspace.
Metaphor:    An arbiter's forensic ledger and tournament wallchart printed in condensed display ink on matte obsidian (or warm archival paper in light mode).
Signature:   Cheat Meter pawn pictogram grid (38 / 39 inline SVG pawns with 1 lit in signal crimson / crisp white) paired with a glowing 95% SVG donut gauge that sweeps calmly on view entry.
Emotion:     Immediate editorial authority within 3 seconds: serious, empirical, unmistakably about chess fair play rather than generic SaaS analytics.
Motion verb: "Register like a tournament clock": crisp 180-520ms cubic-bezier(0.22, 1, 0.36, 1) sweeps on entry; quiet, tactile border/fill responses on pointer hover; zero idle noise under prefers-reduced-motion.
Screenshot:  Cheat Meter desktop hero at 1440px: condensed headline "HOW COMMON IS CHEATING IN ONLINE CHESS?" above the 1 IN 38 pawn pictogram broadsheet card and 95% / 1 IN 39 companion row.
```

## Target Viewport & Constraints

- **Primary target:** Desktop `1440px` (secondary `1280px`). Mobile/tablet optimization is intentionally deferred.
- **Stack:** Zero-build static HTML, CSS, inline SVG, and vanilla JS inside `web/`. Works identically via `python src/web_server.py` and offline `file://` preview.
- **Native cursor:** Preserved everywhere.

## Palette by Role

### Dark Theme (Default: Matte Obsidian)
| Role | Token | Hex / Value | Usage |
|---|---|---|---|
| Ground | `--bg` | `#0E0E0E` | Primary page canvas |
| Ground Subtle | `--bg-subtle` | `#141414` | Inputs, tracks, recessed panels |
| Surface | `--surface` | `#171717` | Broadsheet cards and containers |
| Surface Elevated | `--surface-elevated` | `#202020` | Active tabs, hover rows, raised buttons |
| Ink Primary | `--text` | `#F3F1EC` | Headlines, hero figures, active labels |
| Ink Secondary | `--text-secondary` | `#C7C3BA` | Body copy, table cells |
| Ink Muted | `--text-muted` | `#8E8A81` | Eyebrows, footnotes, captions (AA on `#171717`) |
| Hairline | `--border` | `rgba(243, 241, 236, 0.11)` | 1px card rules and dividers |
| Hairline Strong | `--border-strong` | `rgba(243, 241, 236, 0.24)` | Active/hover borders and controls |
| Signal Crimson | `--signal` | `#FF5A52` | Fair-play bans, headline accent, active pawn, donut arc, Oct-Nov spike |
| Signal Soft | `--signal-soft` | `rgba(255, 90, 82, 0.13)` | Crimson badge tint and subtle glow |
| Signal White | `--signal-white` | `#FFFFFF` | Secondary non-fair-play closure pawn and ratio highlight |
| Positive / Clean | `--accent` | `#3FB984` | Wins, low suspicion, clean baseline bars |
| Caution / Sample | `--warn` | `#E0A538` | Sample banner rule, caveats, plausible rarity |

### Light Theme (Archival Warm Paper)
| Role | Token | Hex / Value | Usage |
|---|---|---|---|
| Ground | `--bg` | `#F5F3EE` | Warm editorial paper ground |
| Ground Subtle | `--bg-subtle` | `#ECE9E1` | Inputs and tracks |
| Surface | `--surface` | `#FFFFFF` | Crisp white broadsheet cards |
| Surface Elevated | `--surface-elevated` | `#F0EDE6` | Active controls and hover states |
| Ink Primary | `--text` | `#141311` | Display headlines and primary numerals |
| Ink Secondary | `--text-secondary` | `#3E3B35` | Body copy and table text |
| Ink Muted | `--text-muted` | `#625E55` | Footnotes and metadata (AA on `#FFFFFF`) |
| Hairline | `--border` | `rgba(20, 19, 17, 0.12)` | 1px structural rules |
| Hairline Strong | `--border-strong` | `rgba(20, 19, 17, 0.26)` | Controls and hover emphasis |
| Signal Crimson | `--signal` | `#D12028` | Deep print crimson for fair-play bans and hero highlights |
| Signal White | `--signal-white` | `#141311` | High-contrast obsidian pawn for secondary closures on light paper |
| Positive / Clean | `--accent` | `#1C6B4E` | Wins, low suspicion, clean baseline |
| Caution / Sample | `--warn` | `#9E6307` | Caveat rules and sample tags |

## Typography

- **Display (`--font-display`):** `"Barlow Condensed", "Arial Narrow", "Roboto Condensed", "Impact", sans-serif` (Google Fonts `Barlow Condensed:wght@600;700;800` with condensed system fallback so `file://` offline previews hold the exact tall poster proportions). Used for uppercase editorial headlines, massive tabular ratios (`1 IN 38`, `95%`, `435,910`), and card titles.
  - Hero headline: `clamp(3.2rem, 5.2vw, 4.9rem)`, `line-height: 0.92`, `letter-spacing: -0.02em`, `text-transform: uppercase`.
  - Massive stat ratio: `clamp(3.6rem, 5.4vw, 5.2rem)`, `line-height: 0.9`, `font-variant-numeric: tabular-nums`.
- **Body & UI (`--font-sans`):** `system-ui, -apple-system, "Segoe UI", Roboto, sans-serif` at `15px` (`line-height: 1.52`, measure `<= 64ch`).
- **Mono Metadata (`--font-mono`):** `ui-monospace, SFMono-Regular, Menlo, Consolas, monospace` with `font-variant-numeric: tabular-nums` for eyebrows, dates, Elo ratings, Z-scores, and sample counts.

## Grid, Radius & Hairline Rhythm

- **Desktop Container:** `max-width: 1280px`, `padding: 36px 32px 72px`.
- **Radius Rule:** Crisp editorial geometry: `4px` (`--radius-sm`) for buttons/inputs/pills, `8px` (`--radius-md`) for panels/cards. Zero soft SaaS `20px` bubbles or blurred drop shadows.
- **Section Rhythm (varied layout families):**
  1. **Cheat Meter Hero:** Left-aligned condensed display headline + compact 2-line intro.
  2. **Signature Broadsheet Band:** Full-width `1 IN 38` feature card with 2x19 SVG pawn grid, followed by an asymmetric 2-column companion row (`95%` glowing donut gauge | `1 IN 39` 39-pawn grid).
  3. **Official Platform Evidence Band:** 3-column hairline-divided editorial ledger (Chess.com Jan 2026 active rate | Chess.com Nov 2026 closures | Lichess 2025 fair-play actions) separated by vertical rules rather than identical floating boxes.
  4. **Monthly Closures Chart:** Full-width inline SVG bar chart (`Jan-Nov 2026`) with crisp baseline, Oct-Nov signal crimson highlight, and structured tabular tooltip bar below.
  5. **Time-Control & Detection Speed Split:** 2-column asymmetric split (left: horizontal time-control bars; right: stacked 4-metric detection speed ledger).
  6. **Methodology Debrief & Caveats:** 5-step horizontal numbered pipeline strip + 2-column mode comparison + understated caveats footer.

## Composition Wireframe (Cheat Meter, 1440px)

```text
+----------------------------------------------------------------------------------+
| [Mark] FAIRPLAY STUDIO   [Audit | Analyzer | Cheat Meter | Hall of Shame | Show] |
+----------------------------------------------------------------------------------+
|                                                                                  |
|  FORENSIC INTEGRITY MONITOR                                                      |
|  HOW COMMON IS CHEATING                                                          |
|  IN ONLINE CHESS?                                                                |
|  Published platform closures vs. independent community checks.                   |
|                                                                                  |
|  +----------------------------------------------------------------------------+  |
|  | FOR THE AVERAGE PLAYER                     INDEPENDENT, SELF-SELECTED      |  |
|  |   1 IN 38                                                                  |  |
|  |   opponents was later banned for fair play violations                      |  |
|  |   [p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p]  (19)          |  |
|  |   [p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][p][*]  (19, 1 lit)   |  |
|  |   2.6% of opponents · average across 16,685 players                        |  |
|  +----------------------------------------------------------------------------+  |
|  +-----------------------------------+  +-------------------------------------+  |
|  |     ( 95% )  [glowing crimson     |  |  1 IN 39                            |  |
|  |               SVG donut ring]     |  |  closed for another reason          |  |
|  |  of players faced at least one    |  |  [13x3 pawn grid, 1 crisp white]    |  |
|  |  opponent later banned            |  |  17,642 checks · 66.2m games        |  |
|  +-----------------------------------+  +-------------------------------------+  |
|                                                                                  |
|  OFFICIAL PLATFORM EVIDENCE                                                      |
|  0.52% ACTIVE CLOSURE RATE   |   435,910 NOV 2026 CLOSURES   |   191,508 LICHESS |
|                                                                                  |
|  [ CHESS.COM 2026 MONTHLY FAIR PLAY CLOSURES - INLINE SVG BAR CHART ]            |
|  [ TIME CONTROLS HORIZONTAL BARS ]  |  [ DETECTION SPEED LEDGER ]                |
|  [ METHODOLOGY DEBRIEF (5-STEP PIPELINE + BROWSER VS DESKTOP) ]                  |
|  [ CAVEATS FOOTER ]                                                              |
+----------------------------------------------------------------------------------+
```

## Motion Language

- **Signature Moment:** On entering `#view-cheatmeter`, the 95% SVG donut ring sweeps from `0` to `95%` (`620ms cubic-bezier(0.22, 1, 0.36, 1)`) and the highlighted signal pawn gently settles in (`260ms` delay) with a soft crimson halo.
- **Interactive Feedback:** Primary buttons invert/shift crisply (`140ms`); nav tabs and filter chips transition border + background; SVG bars highlight cleanly on hover/keyboard focus.
- **Reduced Motion:** `@media (prefers-reduced-motion: reduce)` disables all transitions, animations, and stroke sweeps so every element renders in its final resting state immediately.

## Genericness Check

- *Would a generic model land here?* A generic model produces rounded dark-blue SaaS KPI cards with purple gradients and `Inter` at uniform sizes.
- *What we changed to break out:* Condensed uppercase display type (`Barlow Condensed`) at `4.9rem` paired with matte obsidian `#0E0E0E`, sharp `4px/8px` hairline geometry, bespoke inline SVG pawn pictogram grids (`38` and `39` individual silhouettes) and glowing `95%` donut gauge, hairline-divided official platform ledger, and a true warm-paper archival light mode.

## Inline SVG Chess Sprite System

All icons and chess pieces live in a single inline `<svg>` `<defs>` sprite sheet at the top of `web/index.html` (zero external icon CDNs, offline `file://` safe, styled via `currentColor` + `--signal` + `--text-muted`):

- **6-Piece Editorial Chess Set (`viewBox="0 0 24 30"`):** `#sprite-king`, `#sprite-queen`, `#sprite-rook`, `#sprite-bishop`, `#sprite-knight`, `#sprite-pawn`.
- **Brand & Forensic UI Sprites (`viewBox="0 0 24 24"`):** `#sprite-brand` (28x28), `#sprite-search-square`, `#sprite-clock-dial`, `#sprite-verdict-seal`, `#sprite-scan-radar`, `#sprite-shield-check`, `#sprite-warning-flag`, `#sprite-download-csv`, `#sprite-copy-link`, `#sprite-filter-sliders`, `#sprite-reset-rotate`, `#sprite-keyboard-cue`, `#sprite-spike-flame`, `#sprite-book-method`.
- **Hall of Shame Category Sprites (`viewBox="0 0 24 24"`):** `#sprite-cat-phone`, `#sprite-cat-device`, `#sprite-cat-remote`, `#sprite-cat-paperwork`, `#sprite-cat-online`, `#sprite-cat-unsolved`.
- **Editorial Motifs:** Faint architectural chessboard coordinate grid (`.board-motif-hero`) on Ban Audit and Cheat Meter headers, multi-piece vignettes on sample banners/dividers/empty states, and unique piece emblems per Showcase archetype card.

## Desktop UX & Interaction Conventions

- **One Primary Button:** One filled signal-crimson `.btn-primary` per view (`Scan Games`, `Analyze Game`, `Reset filters`); secondary buttons use crisp hairline outlines or ghost styling.
- **Sticky & Selection-Aware Controls:** Sticky table toolbar in Ban Audit, sticky input bar in Game Analyzer, Shift-click multi-row selection with bottom floating toolbar (`Export selected CSV`, `Copy game URLs`, `Clear selection`).
- **Tactile & Safe Controls:** 1.1s GPU-accelerated hold-to-confirm (`scaleX`) on `Clear cache` (pointer + keyboard `Space`/`Enter`), real-time inline validation, forgiving NFD diacritic-free token search, live PGN mini-preview, recently scanned chips, View Transitions API radial theme switch, connected scan + methodology steppers, and matte skeleton loaders.
- **Motion Restraint:** No particle/confetti bursts; full `prefers-reduced-motion: reduce` support disables sweeps, wipes, and skeleton animations.
- **Ban Audit Finish Animation (`3D Chess.lottie`):** On clean scan completion (`FINISHED`, never on `Pause`/`Stop`), `web/app.js` smoothly scrolls to the 5-card executive summary strip (`#auditSummarySection`) and plays the extracted `animations/12345.json` (`manifest.json` metadata embedded as `window.FAIRPLAY_FINISH_LOTTIE` in `web/finish_animation.js`) once via vendored offline `web/lottie_light.min.js` (SVG renderer, zero runtime CDN fetches, `file://` safe), falling back to the inline `#sprite-king` SVG mark when unavailable or under `prefers-reduced-motion: reduce`.

## Hall of Shame Scroll-Only Globe (`web/world_map.js` + `web/world_data.js`)

- **Offline Map Data:** `world-atlas@2.0.2/countries-110m.json` (Natural Earth 1:110m public domain, ISC license, 177 countries) embedded as `window.WORLD_ATLAS_110M` in `web/world_data.js` and decoded by a pure-JS TopoJSON arc decoder inside `web/world_map.js` (zero external libraries, zero runtime fetches, `file://` safe).
- **Scroll-Only Interaction:** Left sticky stage (~67% width) holds only the orthographic `<canvas>` (`pointer-events: none` so mouse drag/wheel never traps scrolling), subtle corner counter, SVG leader line, and anchored floating callout card. Zero dossier or legend panels below the globe. Right scrolling timeline rail (~33% width) drives shortest-path rotation and zoom via deterministic `requestAnimationFrame` scroll-geometry sync (with `hosLastActiveIdx` retention so fast scrolling never drops the active case to blank). On initial load the globe locks statically on **Argentina** (`-38.4161, -63.6167`, unhighlighted, no pin or callout, HUD label `STARTING LOCATION - ARGENTINA`). Leaving Argentina requires explicit user intent (`wheel`, `PageDown`/`ArrowDown`/`End`/`Space`, row click, or search/filter) plus reaching the bottom edge of the initial map stage (`+36px` margin), with `96px` hysteresis when scrolling back up.
- **Single Signal Crimson Hierarchy:** Primary incident country renders in solid signal crimson (`#FF5A52` dark / `#D12028` light); secondary linked countries render in translucent crimson tint connected by a dashed great-circle arc; `Unsolved` cases (`Borislav Ivanov`) use a translucent dashed crimson border and hollow dashed pin; online cases (`Tigran L. Petrosian`) highlight nationality (`Armenia`, pin on `Yerevan`) with an `"Online"` badge.
- **Pin Callout Auto-Flip & Clamping:** Floating editorial callout card (`296px-340px`) auto-flips left or right of the projected city pin, clamps vertically inside stage bounds, and connects to the pin with a crisp dashed leader line.
- **Spherical Flight Choreography:** `requestAnimationFrame` controller with atomic `flightToken` cancellation interpolates camera orientation using 3D unit-vector **slerp** (`easeInOutCubic`), distance-scaled duration (`660ms-1280ms`), and a parabolic mid-flight zoom dip (`Math.sin(Math.PI * t)`). Phases run seamlessly on both forward and reverse scroll: smooth departure fade (`0-42%`), progressive inter-city travel arc (`0-78%`), destination crimson ramp + pin drop + single pulse ring (`40-88%`), and progressive leader line + callout reveal (`68-100%`). Rapid scrolling cancels the active frame token and launches from the live interpolated vector without snapping or dropping state. Respects `prefers-reduced-motion: reduce`.
