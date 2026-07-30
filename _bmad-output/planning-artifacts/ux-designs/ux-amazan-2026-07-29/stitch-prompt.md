# Google Stitch Producer Prompt — amazan

> amazan is a multi-modal product discovery engine (text or image query → best match + similar products with per-candidate explanation). Built as a portfolio demo for an ML-engineer audience. NOT an e-commerce site — no cart, no checkout, no "shop now." Discovery only.

---

## Design Language

**Brand & Style:** Motion-forward hero. Near-black canvas (`#08090a`) — Linear/Framer tier. Minimal, precise, ML-credible. No e-commerce language.

**Colors:**
- Canvas: `#08090a`
- Card surface: `#121212`
- Card border: `#1e1e1e`
- Accent primary: `#7c3aed` (violet-600), hover: `#8b5cf6`
- Text primary: `#fafafa`
- Text secondary: `#a1a1aa`
- Signal green (budget fit): `#22c55e`
- Signal amber (certification): `#f59e0b`
- Signal blue (category match): `#6366f1`
- Destructive/error: `#ef4444`

**Typography:**
- Headings & body: Inter Variable (weights 400-700)
- UI chrome (sidebars, facet labels, micro-text): system-ui
- Product prices & confidence scores: JetBrains Mono
- Hierarchy: H1 display/48px, H2/32px, body/15px, caption/13px

**Shapes & Spacing:**
- Card radius: 14px, border: 1px `#1e1e1e`
- Input radius: 8px
- Badge/pill radius: 26px
- Grid gap: 16px (Tailwind gap-4)
- Card min width: 280px (CSS grid auto-fill, minmax)
- Page max width: 1280px centered

**Elevation:** No drop shadows (invisible on near-black). Depth via border contrast + layer color.

---

## Page Structure

### 1. Constellation Hero (full viewport, 100vh)
- 4 clusters of ~16 dots each, representing product categories (Electronics, Home & Kitchen, Sports & Outdoors, Books/Media)
- Clusters drift in from screen edges (0-2s), settle into orbital motion around centroids (2-8s)
- Near-black canvas `#08090a`, dots are `#a1a1aa` at idle, brighten to `#fafafa` on approach
- Connection lines between proximal dots within each cluster (thin, 0.5px `#1e1e1e`)
- Logo "amazan" centered, Inter Variable 48px `#fafafa`
- Search bar below logo (see Search section)
- Input placeholder: "Describe what you're looking for"
- **Accessibility:** `prefers-reduced-motion` fallback to static hero card with logo + search bar

### 2. Search Bar (Unified, centered in hero)
- Accepts text OR image (paste/drag-drop/upload button with camera icon)
- No mode switch — single input area
- Image upload button: icon-only, violet accent, tooltip "Upload a photo"
- On image drop: bar pulses with violet glow (processing indicator)
- On submit: constellation reacts

### 3. Constellation → Grid Transition (on query)
- Matched cluster brightens to `#7c3aed` (all dots), other clusters dim to `#27272a`
- Matched cluster dots reorganize from orbital pattern into a tight 4x4 matrix
- The matrix slides downward, expanding as it leaves the canvas area
- As matrix descends, the product card grid scrolls into view from below
- Duration: ~1.5s total — the transition IS the loading animation

### 4. Product Grid
- 3-column on desktop (>1024px), 2-column on tablet (768-1024px), 1-column on mobile (<768px)
- CSS grid: `grid-template-columns: repeat(auto-fill, minmax(280px, 1fr))`, gap 16px
- Cards animate in with staggered fade-up (50ms per card, max 300ms total)
- Brief shimmer pulse on cards as content populates (300ms)

### 5. Product Card (Explanation-forward)
- Image area (top, 16:9 aspect ratio, rounded-top 14px)
- Title (2-line clamp, Inter 15px `#fafafa`)
- Price (JetBrains Mono, 16px `#a1a1aa`)
- 3 signal chips always visible (never hidden):
  - "Category match" → `#6366f1` blue pill
  - "Budget fit" → `#22c55e` green pill
  - "Certified" → `#f59e0b` amber pill
- "Show more like this" text link (ui/small, `#a1a1aa`, hover: `#fafafa`)
- No "buy" or "cart" actions — discovery only

### 6. Signal Chip → Explanation Panel
- Click any signal chip → inline panel expands below the card
- Panel slides open (200ms ease-out)
- Shows specific signal value with color-matched left accent bar:
  - Category: "Category match: 94% — Electronics > Computers > Laptops"
  - Budget: "Budget fit: $42.50 — 12% under your $50 cap"
  - Certification: "Verified refurbished — Amazon Renewed"
- "Close" button (X) dismisses panel

### 7. Post-query Facet (minimal)
- "Narrow by Category" pill next to result count ("142 results")
- Click opens shadcn Command palette (searchable list of categories)
- Not shown until after first query — no pre-query browsing

---

## Breakpoints

| Breakpoint | Grid | Facet | Hero |
|---|---|---|---|
| <768px (mobile) | 1 column | Sheet overlay from bottom | Full viewport, compact search |
| 768-1024px (tablet) | 2 columns | Collapsible drawer left | Full viewport, normal search |
| >1024px (desktop) | 3 columns | Command palette (⌘K) | Full viewport, normal search |

---

## State Behavior

- **Constellation never stops** until user navigates away (no dead states)
- **Searching:** cluster-to-matrix transition IS the loading indicator. No spinner.
- **Empty/no match:** constellation returns to idle orbital motion + message "Nothing quite matches that. Try a different description or drop a photo."
- **Image processing:** search bar pulses violet glow. Constellation nodes pulse subtly.
- **Error:** inline shadcn Alert (destructive variant) in grid area + constellation keeps running
- **Grid loading:** brief shimmer pulse on cards (300ms) after constellation transition

---

## Key Flows

**Mara (product designer):** Lands → sees constellation clusters orbiting → types "walnut armchair mid-century tufted back" → Electronics cluster brightens violet, others dim → cluster reorganizes into matrix → grid slides up → exact match at #1 with signal chips "Category Furniture ✓" → clicks "Explain" on category chip → inline panel shows "Category match: 94% — Electronics > Computers... no, wait: Home > Furniture > Armchairs" → clicks "Show more like this" → grid refines to similar chairs.

**Diego (vintage collector):** Lands → drops photo of a lamp → search bar pulses violet → constellation nodes pulse → grid shows match + 3 alternatives → signal chips show "Budget: N/A (image query)" → camera icon in chip bar indicates image-based match → clicks camera chip → panel: "Based on shape + finish analysis."

---

## Technical Notes (for Stitch context)
- shadcn/ui components on Tailwind 4.3
- Single Vite+React+TypeScript SPA
- Constellation is native Canvas-2D (no Three.js), ~400-500 lines
- Inter Variable: Google Fonts CDN, wght range 100-900
- JetBrains Mono: Google Fonts CDN, wght range 400-700