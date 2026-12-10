import io

import pretty_midi
import pytest

import lattice as L

C, CS, D, DS, E, F, FS, G, GS, A, AS, B = range(12)


def make_midi(bars, bpm=120.0, drums=True):
    """One chord per 4/4 bar; optional drum track full of 'notes' that must be ignored."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    keys = pretty_midi.Instrument(program=0, name="Keys")
    bar = 4 * 60.0 / bpm
    for i, pitches in enumerate(bars):
        for p in pitches:
            keys.notes.append(pretty_midi.Note(velocity=90, pitch=p, start=i * bar, end=(i + 1) * bar))
    pm.instruments.append(keys)
    if drums:
        kit = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        for i in range(len(bars) * 4):
            for p in (36, 38, 42, 49):  # kick, snare, hats, crash — would read as C, D, F#, C#
                kit.notes.append(pretty_midi.Note(velocity=100, pitch=p, start=i * bar / 4, end=i * bar / 4 + 0.1))
        pm.instruments.append(kit)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


# ── Grid ──

def test_pc_formula_every_node():
    for tonic in range(12):
        for a, b, p in L.nodes(tonic):
            assert p == (tonic + 7 * a + 4 * b) % 12


def test_axes():
    assert L.pc(1, 0) == G       # fifth
    assert L.pc(0, 1) == E       # major third
    assert L.pc(1, -1) == DS     # minor third
    assert L.pc(2, 0) == D       # whole tone = two fifths


@pytest.mark.parametrize("tonic", range(12))
@pytest.mark.parametrize("root", range(12))
@pytest.mark.parametrize("quality", ["major", "minor"])
def test_every_triad_places_as_one_triangle(tonic, root, quality):
    tri = L.place_triad(root, quality, tonic)
    assert tri is not None
    assert all(L.in_window(*v) for v in tri)
    got = sorted(L.pc(a, b, tonic) for a, b in tri)
    want = sorted((root + iv) % 12 for iv in L.TRIADS[quality])
    assert got == want


def test_c_major_key_run_is_unbroken_on_line_of_fifths():
    run = L.key_run("Major")
    assert all(b == 0 for _, b in run)
    assert [L.pc(a, b, C) for a, b in run] == [F, C, G, D, A, E, B]


def test_a_minor_run_same_notes_tonic_at_origin():
    run = L.key_run("Minor")
    assert [L.pc(a, b, A) for a, b in run] == [F, C, G, D, A, E, B]
    assert (0, 0) in run


# ── MIDI ──

def test_drums_are_ignored():
    m = L.extract_notes(make_midi([[60, 64, 67]], drums=True))
    assert {n.pc for n in m.notes} == {C, E, G}


def test_one_four_five_six_progression():
    # I–vi–IV–V in C: C, Am, F, G
    midi = make_midi([[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62]])
    m = L.extract_notes(midi)
    assert L.progression(m) == [(C, "major"), (A, "minor"), (F, "major"), (G, "major")]


def test_repeated_bars_collapse():
    m = L.extract_notes(make_midi([[60, 64, 67], [60, 64, 67], [55, 59, 62]]))
    assert L.progression(m) == [(C, "major"), (G, "major")]


def test_strip_counts_note_changes():
    strip = L.progression_strip([(C, "major"), (A, "minor"), (F, "major"), (G, "major")], C)
    assert strip == [("C", None), ("Am", 1), ("F", 1), ("G", 3)]


def test_pc_weights_window():
    notes = [L.Note(60, 0.0, 2.0), L.Note(67, 1.0, 3.0)]
    w = L.pc_weights(notes, 0.0, 2.0)
    assert w[C] == pytest.approx(2.0) and w[G] == pytest.approx(1.0)


# ── Tension ──

def test_diatonic_tritone_in_c_major_is_b_f():
    # The vii° chord (B dim) carries the key's only tritone, B–F — the 'dissonant' badge in the Theory tab
    assert L.tritone_pairs(L.scale_pcs(C, "Major")) == [(F, B)]


def test_tritone_in_different_bars_is_not_linked():
    # F alone in bar 1, B alone in bar 2: never sound in the same bar
    m = L.extract_notes(make_midi([[65], [71]], drums=False))
    assert L.bar_tritones(m) == []


def test_tritone_in_same_bar_is_linked():
    # F and B in the same bar (B diminished: B D F)
    m = L.extract_notes(make_midi([[71, 74, 77]], drums=False))
    assert L.bar_tritones(m) == [(F, B)]


def test_tritone_pair_nodes_are_six_apart():
    u, v = L.nearest_pair(F, B, C)
    assert {L.pc(*u, C), L.pc(*v, C)} == {F, B}


# ── Render ──

def test_render_is_deterministic_and_complete():
    midi = make_midi([[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62]])
    m = L.extract_notes(midi)
    view = L.LatticeView(tonic=C, mode="Major", confidence=0.82,
                         weights=L.pc_weights(m.notes), chords=L.progression(m),
                         tritones=L.bar_tritones(m))
    a, b = L.render_svg(view), L.render_svg(view)
    assert a == b
    assert a.startswith("<svg") and a.endswith("</svg>")
    assert a.count("<polygon") == 4
    assert "key confidence 82%" in a
    assert "\n" not in a  # one line, safe inside st.markdown


def test_audio_only_shows_key_layer_only():
    svg = L.render_svg(L.LatticeView(tonic=A, mode="Minor", confidence=0.6))
    assert "<polygon" not in svg and "Tritone" not in svg
    assert "A Minor" in svg


def test_render_draws_only_given_tritones():
    base = dict(tonic=C, mode="Major", weights=[1.0] * 12)
    assert "Tritone" not in L.render_svg(L.LatticeView(**base))
    assert L.render_svg(L.LatticeView(**base, tritones=[(F, B)])).count("<title>Tritone") == 1


# ── Path truncation ──

def test_truncation_note_for_long_progressions():
    chords = [(C, "major"), (G, "major")] * 15   # 30 chord entries
    assert L.truncation_note(len(chords)) == "Showing the first 24 of 30 chords."
    assert len(L.placed_chords(C, chords)) == 24
    assert L.truncation_note(24) is None


# ── Estimated underlying triads (extended chords, bass tie-break) ──

def one_bar(pitches, arpeggiate=False):
    """A single 4/4 bar at 120 BPM; arpeggiate plays the notes one after another."""
    if not arpeggiate:
        return L.extract_notes(make_midi([pitches], drums=False))
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=0)
    step = 2.0 / len(pitches)
    for i, p in enumerate(pitches):
        inst.notes.append(pretty_midi.Note(velocity=90, pitch=p, start=i * step, end=(i + 1) * step))
    pm.instruments.append(inst)
    buf = io.BytesIO()
    pm.write(buf)
    return L.extract_notes(buf.getvalue())


@pytest.mark.parametrize("pitches,want", [
    ([60, 64, 67], (C, "major")),            # C major
    ([57, 60, 64], (A, "minor")),            # A minor
    ([57, 60, 64, 67], (A, "minor")),        # Am7, root position: Am and C tie, bass A decides
])
def test_block_chords(pitches, want):
    assert L.progression(one_bar(pitches)) == [want]


def test_inverted_am7_reads_as_c_known_limitation():
    # Am7 with C in the bass (C E G A): the same tie goes to C. Documented limitation, not a bug fix.
    assert L.progression(one_bar([48, 64, 67, 69])) == [(C, "major")]


def test_arpeggiated_triad_reads_as_its_chord():
    assert L.progression(one_bar([60, 64, 67, 72], arpeggiate=True)) == [(C, "major")]


@pytest.mark.parametrize("pitches", [
    [60, 65, 67],          # Csus4
    [60, 62, 67],          # Csus2
    [59, 62, 65],          # B diminished
])
def test_suspended_and_diminished_draw_no_triangle(pitches):
    assert L.progression(one_bar(pitches)) == []


def test_bass_breaks_only_exact_ties():
    w = [0.0] * 12
    for pc_, x in ((A, 1.0), (C, 1.0), (E, 1.0), (G, 1.5)):   # G held longer: C triad outweighs Am
        w[pc_] = x
    assert L.detect_triad(w, bass=A) == (C, "major")


def test_bass_pc_is_lowest_sounding_note():
    notes = [L.Note(64, 0, 2), L.Note(45, 0, 2), L.Note(40, 3, 4)]
    assert L.bass_pc(notes, 0, 2) == A


def test_svg_keeps_readable_min_width():
    svg = L.render_svg(L.LatticeView(tonic=C, mode="Major"))
    assert f"min-width:{L.MIN_WIDTH_PX}px" in svg
    assert 13 * L.MIN_WIDTH_PX / 752 >= 11   # note labels stay >= 11 px at the narrowest width
