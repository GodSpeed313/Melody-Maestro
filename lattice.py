"""Harmonic Lattice — a Tonnetz view of a key, its notes and its chords.

Pure functions only (no Streamlit), so everything here is unit-testable.

Grid model: a node at integer coordinates (a, b) holds the pitch class
    pc(a, b) = (tonic + 7a + 4b) mod 12
so a step along a is a perfect fifth and a step along b is a major third.
Major triads are up-triangles (0,0)(1,0)(0,1); minor triads are
down-triangles (0,0)(1,0)(1,-1). The row b = 0 is the line of fifths.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from html import escape

NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Window of the grid shown, relative to the tonic node at (0, 0).
A_RANGE = range(-5, 6)   # 11 columns: fits a major key (a = -1..5) and a minor key (a = -4..2)
B_RANGE = range(-2, 3)   # 5 rows

TRIADS = {'major': (0, 4, 7), 'minor': (0, 3, 7)}

# Share of a bar's sounding time each triad tone needs before the bar counts as that chord.
CHORD_TONE_MIN_SHARE = 0.05


# ── Grid math ────────────────────────────────────────────────────────────────

def pc(a: int, b: int, tonic: int = 0) -> int:
    """Pitch class of node (a, b) when the tonic sits at (0, 0)."""
    return (tonic + 7 * a + 4 * b) % 12


def nodes(tonic: int = 0) -> list[tuple[int, int, int]]:
    """Every node in the window as (a, b, pitch class)."""
    return [(a, b, pc(a, b, tonic)) for b in B_RANGE for a in A_RANGE]


def in_window(a: int, b: int) -> bool:
    return a in A_RANGE and b in B_RANGE


def xy(a: float, b: float) -> tuple[float, float]:
    """Hex axial layout: x = a + b/2, y = b·√3/2 (b grows upward)."""
    return a + b / 2, b * math.sqrt(3) / 2


def key_run(mode: str) -> list[tuple[int, int]]:
    """The 7 diatonic nodes of the key on the line of fifths (b = 0)."""
    span = range(-1, 6) if mode == 'Major' else range(-4, 3)
    return [(a, 0) for a in span]


def scale_pcs(tonic: int, mode: str) -> set[int]:
    return {pc(a, b, tonic) for a, b in key_run(mode)}


def triangle(a: int, b: int, quality: str) -> list[tuple[int, int]]:
    if quality == 'major':
        return [(a, b), (a + 1, b), (a, b + 1)]
    return [(a, b), (a + 1, b), (a + 1, b - 1)]


def place_triad(root: int, quality: str, tonic: int,
                near: tuple[float, float] = (0.0, 0.0)) -> list[tuple[int, int]] | None:
    """Triangle for a triad, choosing the copy inside the window nearest `near` (screen units)."""
    best, best_d = None, None
    for a, b, p in nodes(tonic):
        if p != root:
            continue
        tri = triangle(a, b, quality)
        if not all(in_window(*v) for v in tri):
            continue
        cx, cy = centroid(tri)
        d = (cx - near[0]) ** 2 + (cy - near[1]) ** 2
        if best_d is None or d < best_d - 1e-9:
            best, best_d = tri, d
    return best


def centroid(tri: list[tuple[int, int]]) -> tuple[float, float]:
    pts = [xy(a, b) for a, b in tri]
    return sum(p[0] for p in pts) / 3, sum(p[1] for p in pts) / 3


def chord_name(root: int, quality: str) -> str:
    return NOTES[root] + ('' if quality == 'major' else 'm')


# ── MIDI reading ─────────────────────────────────────────────────────────────

@dataclass
class Note:
    pitch: int
    start: float
    end: float

    @property
    def pc(self) -> int:
        return self.pitch % 12

    @property
    def length(self) -> float:
        return max(self.end - self.start, 0.0)


@dataclass
class MidiNotes:
    notes: list[Note] = field(default_factory=list)
    bars: list[float] = field(default_factory=list)   # bar start times (s)
    end: float = 0.0


def extract_notes(midi_bytes: bytes) -> MidiNotes:
    """Pitched notes with times, drum tracks skipped, plus bar start times."""
    import pretty_midi  # local import keeps the grid math importable without it

    midi = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    notes = [
        Note(n.pitch, float(n.start), float(n.end))
        for inst in midi.instruments if not inst.is_drum
        for n in inst.notes
    ]
    end = float(midi.get_end_time())
    bars = [float(t) for t in midi.get_downbeats()] or [0.0]
    return MidiNotes(notes=notes, bars=bars, end=end)


def pc_weights(notes: list[Note], start: float = 0.0, end: float = math.inf) -> list[float]:
    """Seconds each pitch class sounds between start and end."""
    w = [0.0] * 12
    for n in notes:
        overlap = min(n.end, end) - max(n.start, start)
        if overlap > 0:
            w[n.pc] += overlap
    return w


def detect_triad(weights: list[float], bass: int | None = None) -> tuple[int, str] | None:
    """Estimated underlying major or minor triad for one window, or None.

    An estimate, not a chord identification. Each candidate triad needs every tone to hold
    at least CHORD_TONE_MIN_SHARE of the window. Candidates rank by:
      1. total weight of their three tones;
      2. on an exact tie, the triad whose root is the bass (lowest-sounding) pitch class;
      3. then the root's own weight (the former root bonus), then a fixed order.
    So root-position Am7 (A C E G, equal weights) reads Am, but an inverted Am7 with C in
    the bass reads C: inversions and ambiguous extended chords are known limitations.
    Suspended and diminished chords have no major/minor triad and return None.
    """
    total = sum(weights)
    if total <= 0:
        return None
    tol = 1e-9 * total
    best_key, best = None, None
    for root in range(12):
        for quality, ivs in TRIADS.items():
            tones = [(root + iv) % 12 for iv in ivs]
            if not all(weights[t] >= CHORD_TONE_MIN_SHARE * total for t in tones):
                continue
            base = sum(weights[t] for t in tones)
            key = (round(base / tol) if tol else base, root == bass, weights[root], -root, quality == 'major')
            if best_key is None or key > best_key:
                best_key, best = key, (root, quality)
    return best


def bass_pc(notes: list[Note], start: float = 0.0, end: float = math.inf) -> int | None:
    """Pitch class of the lowest note sounding between start and end."""
    pitches = [n.pitch for n in notes if min(n.end, end) - max(n.start, start) > 0]
    return min(pitches) % 12 if pitches else None


def progression(m: MidiNotes) -> list[tuple[int, str]]:
    """One estimated triad per bar (1-bar windows), repeats collapsed, bars with no triad skipped."""
    edges = list(m.bars) + [m.end]
    out: list[tuple[int, str]] = []
    for s, e in zip(edges, edges[1:]):
        if e <= s:
            continue
        t = detect_triad(pc_weights(m.notes, s, e), bass_pc(m.notes, s, e))
        if t and (not out or out[-1] != t):
            out.append(t)
    return out


def tritone_pairs(present: set[int]) -> list[tuple[int, int]]:
    """Pitch-class pairs six semitones apart where both are present."""
    return [(p, p + 6) for p in range(6) if p in present and p + 6 in present]


def bar_tritones(m: MidiNotes) -> list[tuple[int, int]]:
    """Tritone pairs whose two notes both sound within the same 1-bar window.

    Uses the same windows as chord detection, so an F in bar 1 and a B in bar 4 are not linked.
    """
    edges = list(m.bars) + [m.end]
    found: set[tuple[int, int]] = set()
    for s, e in zip(edges, edges[1:]):
        if e <= s:
            continue
        w = pc_weights(m.notes, s, e)
        found.update(tritone_pairs({i for i, x in enumerate(w) if x > 0}))
    return sorted(found)


def nearest_pair(p: int, q: int, tonic: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """The closest two nodes in the window holding pitch classes p and q."""
    ps = [(a, b) for a, b, x in nodes(tonic) if x == p]
    qs = [(a, b) for a, b, x in nodes(tonic) if x == q]

    def dist(u, v):
        (x1, y1), (x2, y2) = xy(*u), xy(*v)
        return (x1 - x2) ** 2 + (y1 - y2) ** 2 + 1e-6 * (abs(x1) + abs(x2))

    return min(((u, v) for u in ps for v in qs), key=lambda uv: dist(*uv))


# ── Rendering ────────────────────────────────────────────────────────────────

SCALE = 56          # px per grid unit
MARGIN = 40
R = 17              # node radius
MAX_PATH = 24       # chord entries drawn (23 transitions)

C_BG, C_NODE, C_EDGE = '#0f172a', '#1e1b4b', '#312e81'
C_NODE_SCALE, C_NODE_RUN = '#3b1d6e', '#5b21b6'   # solid fills so labels stay readable
HEADER = 28         # px reserved above the grid for the key label
# Narrowest on-screen width: keeps 13-unit note labels at >= 11 px (13 * 640 / 752 = 11.06).
# Narrower screens scroll the lattice container sideways instead of shrinking it.
MIN_WIDTH_PX = 640
C_TEXT, C_QUIET = '#e2e8f0', '#64748b'
C_KEY, C_CHORD, C_PATH, C_TENSION = '#a78bfa', '#60a5fa', '#fbbf24', '#f87171'


@dataclass
class LatticeView:
    tonic: int
    mode: str
    confidence: float | None = None
    weights: list[float] | None = None
    chords: list[tuple[int, str]] = field(default_factory=list)
    tritones: list[tuple[int, int]] = field(default_factory=list)   # from bar_tritones()
    show_key: bool = True
    show_heat: bool = True
    show_chords: bool = True
    show_path: bool = True
    show_tension: bool = True


def placed_chords(tonic: int, chords: list[tuple[int, str]]) -> list[list[tuple[int, int]]]:
    """Triangles for a progression, each placed near the previous one so the path stays short."""
    out, near = [], (0.0, 0.0)
    for root, q in chords[:MAX_PATH]:
        tri = place_triad(root, q, tonic, near)
        if tri is None:
            continue
        out.append(tri)
        near = centroid(tri)
    return out


def render_svg(v: LatticeView) -> str:
    xs = [xy(a, b)[0] for a, b, _ in nodes(v.tonic)]
    ys = [xy(a, b)[1] for a, b, _ in nodes(v.tonic)]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    W = round((x1 - x0) * SCALE + 2 * MARGIN)
    H = round((y1 - y0) * SCALE + 2 * MARGIN + HEADER)

    def Pf(x, y):
        return round((x - x0) * SCALE + MARGIN, 1), round((y1 - y) * SCALE + MARGIN + HEADER, 1)

    def P(a, b):
        return Pf(*xy(a, b))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" '
        f'role="img" aria-label="Harmonic lattice for {NOTES[v.tonic]} {v.mode}" '
        f'style="min-width:{MIN_WIDTH_PX}px;background:{C_BG};border-radius:12px;font-family:sans-serif;">'
    ]

    # Grid edges (fifths, major thirds, minor thirds)
    for a, b, _ in nodes(v.tonic):
        for da, db in ((1, 0), (0, 1), (1, -1)):
            if in_window(a + da, b + db):
                (xa, ya), (xb, yb) = P(a, b), P(a + da, b + db)
                parts.append(f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" '
                             f'stroke="{C_EDGE}" stroke-width="1"/>')

    # Line of fifths guide
    (lx0, ly), (lx1, _) = P(A_RANGE[0], 0), P(A_RANGE[-1], 0)
    parts.append(f'<line x1="{lx0}" y1="{ly}" x2="{lx1}" y2="{ly}" stroke="{C_QUIET}" '
                 f'stroke-width="1" stroke-dasharray="2 4"/>')

    # Chord triangles
    tris = placed_chords(v.tonic, v.chords) if (v.show_chords or v.show_path) else []
    if v.show_chords:
        for tri in tris:
            pts = ' '.join(f'{x},{y}' for x, y in (P(*p) for p in tri))
            parts.append(f'<polygon points="{pts}" fill="{C_CHORD}" fill-opacity="0.22" '
                         f'stroke="{C_CHORD}" stroke-width="1.5"/>')

    # Nodes
    run = set(key_run(v.mode)) if v.show_key else set()
    in_scale = scale_pcs(v.tonic, v.mode) if v.show_key else set()
    peak = max(v.weights) if v.weights else 0
    for a, b, p in nodes(v.tonic):
        x, y = P(a, b)
        fill, stroke, sw = C_NODE, C_EDGE, 1
        if (a, b) in run:
            fill, stroke, sw = C_NODE_RUN, C_KEY, 2
        elif p in in_scale:
            fill, stroke = C_NODE_SCALE, C_KEY
        tip = NOTES[p]
        if v.show_heat and v.weights and peak > 0 and v.weights[p] > 0:
            heat = v.weights[p] / peak
            parts.append(f'<circle cx="{x}" cy="{y}" r="{R + 4}" fill="none" stroke="{C_PATH}" '
                         f'stroke-width="{round(1.5 + 3 * heat, 1)}" '
                         f'stroke-opacity="{round(0.35 + 0.65 * heat, 2)}"/>')
            tip += f' — held {v.weights[p]:.1f}s'
        parts.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="{fill}" '
                     f'stroke="{stroke}" stroke-width="{sw}"><title>{escape(tip)}</title></circle>')
        if (a, b) == (0, 0) and v.show_key:
            parts.append(f'<circle cx="{x}" cy="{y}" r="{R - 4}" fill="none" '
                         f'stroke="{C_KEY}" stroke-width="2"/>')
        parts.append(f'<text x="{x}" y="{y + 4.5}" text-anchor="middle" font-size="13" '
                     f'font-weight="700" fill="{C_TEXT}" pointer-events="none">{NOTES[p]}</text>')

    # Tension axes (on top of the nodes, trimmed to their edges)
    if v.show_tension:
        for p, q in v.tritones:
            (xa, ya), (xb, yb) = (P(*n) for n in nearest_pair(p, q, v.tonic))
            length = math.hypot(xb - xa, yb - ya) or 1.0
            ux, uy = (xb - xa) / length, (yb - ya) / length
            t = R + 6
            parts.append(f'<line x1="{round(xa + ux * t, 1)}" y1="{round(ya + uy * t, 1)}" '
                         f'x2="{round(xb - ux * t, 1)}" y2="{round(yb - uy * t, 1)}" stroke="{C_TENSION}" '
                         f'stroke-width="2.5" stroke-dasharray="6 5">'
                         f'<title>Tritone {NOTES[p]}–{NOTES[q]}</title></line>')

    # Progression path, numbered
    if v.show_path and len(tris) > 1:
        cs = [Pf(*centroid(t)) for t in tris]
        d = ' '.join(f'{"M" if i == 0 else "L"}{x},{y}' for i, (x, y) in enumerate(cs))
        parts.append(f'<path d="{d}" fill="none" stroke="{C_PATH}" stroke-width="2" '
                     f'stroke-linejoin="round" opacity="0.9"/>')
    if v.show_path and tris:
        for i, (x, y) in enumerate(Pf(*centroid(t)) for t in tris):
            parts.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{C_PATH}"/>'
                         f'<text x="{x}" y="{y + 3.5}" text-anchor="middle" font-size="10" '
                         f'font-weight="700" fill="{C_BG}">{i + 1}</text>')

    # Header label
    label = f'{NOTES[v.tonic]} {v.mode}'
    if v.confidence is not None:
        label += f' · key confidence {v.confidence:.0%}'
    parts.append(f'<text x="{MARGIN - 24}" y="26" font-size="14" font-weight="700" '
                 f'fill="{C_KEY}">{escape(label)}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def progression_strip(chords: list[tuple[int, str]], tonic: int) -> list[tuple[str, int | None]]:
    """Chord names in order, each with how many pitch classes changed from the previous chord.

    1 = two shared notes (the triangles share an edge), 2 = one shared note, 3 = none.
    None for the first chord. This counts common tones only; it ignores register and
    which voice moves where, so it is a measure of harmonic similarity, not voice-leading.
    """
    out: list[tuple[str, int | None]] = []
    prev: set[int] | None = None
    for root, q in chords[:MAX_PATH]:
        tones = {(root + iv) % 12 for iv in TRIADS[q]}
        out.append((chord_name(root, q), None if prev is None else 3 - len(prev & tones)))
        prev = tones
    return out


def truncation_note(n_chords: int) -> str | None:
    """Message when the path shows fewer chords than the file has, else None. MAX_PATH counts chords, not transitions."""
    if n_chords > MAX_PATH:
        return f"Showing the first {MAX_PATH} of {n_chords} chords."
    return None
