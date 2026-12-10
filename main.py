import os
import tempfile
import datetime
import time
from dotenv import load_dotenv
import streamlit as st
import streamlit.components.v1 as components
import librosa
import numpy as np
import pretty_midi
from openai import OpenAI
import lattice
import ai_client
from governance.runtime_resolver import (
    build_audio_session_state,
    build_midi_session_state,
    run_resolver,
    run_genre_resolver,
)

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="The Architect",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom styling ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header { text-align: center; padding: 2rem 0 1rem 0; }
    .main-header h1 {
        font-size: 2.6rem;
        font-weight: 700;
        letter-spacing: -1px;
        background: linear-gradient(135deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
    }
    .main-header p { font-size: 0.95rem; color: #9ca3af; margin-top: 0; }

    .stat-box {
        background: linear-gradient(135deg, #1e1b4b, #1e293b);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.1rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stat-label {
        font-size: 0.7rem; color: #94a3b8;
        text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;
    }
    .stat-value {
        font-size: 1.9rem; font-weight: 700; color: #a78bfa;
        line-height: 1.2; margin-top: 0.2rem;
    }
    .stat-value-sm {
        font-size: 1.25rem; font-weight: 700; color: #a78bfa;
        line-height: 1.3; margin-top: 0.2rem;
    }

    .move-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 0.65rem;
        border-left: 4px solid #a78bfa;
    }
    .move-title {
        font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.1em; color: #a78bfa; margin-bottom: 0.35rem;
    }
    .move-body { font-size: 0.9rem; color: #cbd5e1; line-height: 1.6; }

    /* ── Executive Producer Audit styles ── */
    .audit-header {
        font-size: 1.05rem; font-weight: 700; color: #f1f5f9;
        text-transform: uppercase; letter-spacing: 0.12em;
        margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem;
    }

    .vibe-score-box {
        background: linear-gradient(135deg, #0f172a, #1e1b4b);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.4rem;
        text-align: center;
        margin-bottom: 0.65rem;
    }
    .vibe-score-label {
        font-size: 0.7rem; color: #94a3b8;
        text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .vibe-score-number {
        font-size: 3.2rem; font-weight: 800; line-height: 1;
        margin-bottom: 0.3rem;
    }
    .vibe-score-number.hot   { color: #34d399; }
    .vibe-score-number.mid   { color: #fbbf24; }
    .vibe-score-number.cold  { color: #f87171; }
    .vibe-score-tag {
        display: inline-block;
        font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.08em; padding: 0.2rem 0.6rem;
        border-radius: 999px; margin-bottom: 0.6rem;
    }
    .vibe-score-tag.hot  { background: #064e3b; color: #34d399; }
    .vibe-score-tag.mid  { background: #451a03; color: #fbbf24; }
    .vibe-score-tag.cold { background: #450a0a; color: #f87171; }
    .vibe-reason { font-size: 0.85rem; color: #94a3b8; line-height: 1.55; }

    .audit-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 0.65rem;
    }
    .audit-card-title {
        font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.1em; margin-bottom: 0.5rem;
    }
    .audit-card-title.arrangement { color: #60a5fa; border-left: 3px solid #60a5fa; padding-left: 0.5rem; }
    .audit-card-title.sonic       { color: #f472b6; border-left: 3px solid #f472b6; padding-left: 0.5rem; }
    .audit-card-body { font-size: 0.88rem; color: #cbd5e1; line-height: 1.65; }

    .freq-bar-wrap { margin: 0.6rem 0 0.2rem 0; }
    .freq-bar-label {
        font-size: 0.72rem; color: #64748b; text-transform: uppercase;
        letter-spacing: 0.06em; margin-bottom: 0.15rem; display: flex;
        justify-content: space-between;
    }
    .freq-bar-track {
        height: 6px; border-radius: 4px; background: #1e293b; overflow: hidden;
        margin-bottom: 0.35rem;
    }
    .freq-bar-fill {
        height: 100%; border-radius: 4px;
        transition: width 0.5s ease;
    }
    .freq-bar-fill.low  { background: #f472b6; }
    .freq-bar-fill.mid  { background: #a78bfa; }
    .freq-bar-fill.high { background: #38bdf8; }

    /* ── MIDI instrument list ── */
    .midi-inst-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 0.45rem 0;
        border-bottom: 1px solid #1e293b;
        font-size: 0.85rem; color: #cbd5e1;
    }
    .midi-inst-row:last-child { border-bottom: none; }
    .midi-inst-name { color: #a78bfa; font-weight: 600; }
    .midi-inst-notes { color: #64748b; font-size: 0.78rem; }
    .midi-drum-badge {
        font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.06em; background: #1e1b4b; color: #a78bfa;
        border-radius: 4px; padding: 0.1rem 0.35rem; margin-left: 0.4rem;
    }

    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #334155, transparent);
        margin: 1.25rem 0;
    }

    .sidebar-header {
        font-size: 1rem; font-weight: 700; color: #a78bfa;
        margin-bottom: 0.25rem; padding-bottom: 0.5rem;
        border-bottom: 1px solid #1e293b;
    }
    .sidebar-context {
        background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
        padding: 0.65rem 0.85rem; font-size: 0.78rem; color: #94a3b8;
        margin-bottom: 0.75rem; line-height: 1.5;
    }
    .sidebar-context span { color: #a78bfa; font-weight: 600; }

    .footer-note {
        text-align: center; color: #475569; font-size: 0.72rem; margin-top: 1.5rem;
    }

    /* ── Chord tension badges ── */
    .tension-badge {
        font-size: 0.58rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.06em; text-align: center;
        margin-top: -0.15rem; margin-bottom: 0.3rem;
    }

    /* ── Pi Script audit card ── */
    .pi-audit-item {
        display: flex; align-items: flex-start; gap: 0.75rem;
        padding: 0.45rem 0; border-bottom: 1px solid #0f172a; font-size: 0.85rem;
    }
    .pi-audit-item:last-child { border-bottom: none; }
    .pi-audit-label { color: #a78bfa; font-weight: 600; min-width: 180px; flex-shrink: 0; }
    .pi-audit-eval  { color: #64748b; font-size: 0.8rem; }

    [data-testid="stChatMessage"] {
        background: #0f172a !important;
        border: 1px solid #1e293b !important;
        border-radius: 10px !important;
        margin-bottom: 0.4rem !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────────────────
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "midi_analysis" not in st.session_state:
    st.session_state.midi_analysis = None
if "theory_chord_idx" not in st.session_state:
    st.session_state.theory_chord_idx = None
if "style_history" not in st.session_state:
    st.session_state.style_history = []


# ── Genre context dictionary ────────────────────────────────────────────────────
GENRE_CONTEXT = {
    "Rap": {
        "sonic_refs": ["808s", "trap hi-hat rolls", "hard-hitting kicks", "dark melodies", "street energy", "punchy snares", "layered ad-libs"],
        "drums":   "trap patterns, 808 sub kicks, rolling hi-hats, snappy snares",
        "texture": "dark synth pads, vocal chops, ominous melodies, heavy bass lines",
        "mix":     "punchy low-end, clear vocal space, controlled 808 sub",
        "forbidden": ["house", "club", "dance floor", "EDM", "pop crossover", "four-on-the-floor"],
    },
    "Hip-Hop": {
        "sonic_refs": ["boom bap or trap influence", "sample-flipping", "heavy kicks", "snappy snares", "melodic loops", "raw energy"],
        "drums":   "boom bap or trap patterns, weighty kicks, crisp snares, swinging hi-hats",
        "texture": "sampled loops, vocal layers, warm pads, melodic hooks",
        "mix":     "balanced low-end, clear mid presence, punchy transients",
        "forbidden": ["house", "club", "dance floor", "EDM", "pop crossover"],
    },
    "R&B": {
        "sonic_refs": ["smooth chord voicings", "layered harmonies", "lush pads", "silky vocal presence", "emotional progressions", "warm bass"],
        "drums":   "laid-back groove, soft kick, snappy snare or clap, subtle hi-hats",
        "texture": "lush pads, warm Rhodes, smooth synth leads, rich chord stacks",
        "mix":     "warm vocal-forward mix, smooth low-end, polished high-end",
        "forbidden": ["trap", "808 sub", "street energy", "hard-hitting", "EDM", "house"],
    },
    "Old School R&B / Hip-Hop": {
        "sonic_refs": ["soul samples", "boom bap grooves", "warm Rhodes", "MPC-style chops", "vinyl crackle texture", "dusty drum breaks", "classic hip-hop energy"],
        "drums":   "boom bap breaks, dusty snares, swinging hi-hats, MPC-chopped samples",
        "texture": "soul samples, warm Rhodes, vinyl texture, classic loop-based arrangements",
        "mix":     "warm slightly lo-fi character, punchy but not over-compressed",
        "forbidden": ["trap", "808", "modern trap", "EDM", "house", "club", "dance floor"],
    },
    "Pop": {
        "sonic_refs": ["catchy hooks", "polished production", "layered vocals", "bright synths", "punchy drums", "radio-ready mix"],
        "drums":   "punchy kick, bright snare, driving hi-hats, clean programming",
        "texture": "bright synth leads, layered vocals, wide stereo pads, sparkly high-end",
        "mix":     "loud bright wide mix, modern loudness standard, hook-forward",
        "forbidden": [],
    },
    "Alternative Rock": {
        "sonic_refs": ["distorted guitars", "live drum feel", "raw mix energy", "powerful riffs", "dynamic range", "gritty texture"],
        "drums":   "live-feeling kick and snare, driving hi-hats, crash cymbals, natural room sound",
        "texture": "distorted guitars, overdriven bass, raw synth layers, layered guitars",
        "mix":     "raw wide dynamic mix, natural transients, not over-compressed",
        "forbidden": ["808", "trap", "EDM", "house", "club"],
    },
    "Drill": {
        "sonic_refs": ["sliding 808s", "dark piano loops", "hi-hat triplets", "aggressive snares", "ominous strings", "minimalist arrangements"],
        "drums":   "sparse kick pattern, heavy sliding 808, snappy snare, rapid hi-hat triplets",
        "texture": "dark minor piano melodies, ominous string stabs, minimal layers, atmospheric pads",
        "mix":     "heavy sub-bass 808, crisp hi-hats, punchy snare, dark atmospheric low-mid",
        "forbidden": ["house", "dance floor", "EDM", "bright", "uplifting", "pop crossover", "four-on-the-floor"],
    },
    "Afrobeats": {
        "sonic_refs": ["afro-percussion layers", "offbeat rhythms", "melodic hooks", "talking drum feel", "call-and-response", "warm organic textures"],
        "drums":   "skip hi-hat pattern, heavy offbeat kick, claps and shakers, talking drum feel, afro-percussion layers",
        "texture": "melodic synth leads, guitar-influenced melodies, warm pads, vocal chops, layered percussion",
        "mix":     "warm mid-forward mix, punchy percussion, clear melodic space, balanced dynamics",
        "forbidden": ["808 slides", "dark ominous", "trap hi-hats", "aggressive street energy"],
    },
    "Neo-Soul": {
        "sonic_refs": ["warm Rhodes", "jazz chord extensions", "live-feel drums", "organic bass", "9th chords", "layered harmonies"],
        "drums":   "slightly behind the beat, warm snares, brushed hi-hats, shuffle feel, ghost notes",
        "texture": "warm Rhodes and electric piano, jazz-influenced chord voicings, organic bass, vocal harmonies",
        "mix":     "warm analog feel, balanced dynamics, vocal-forward, not over-compressed, natural transients",
        "forbidden": ["trap", "808", "modern pop production", "bright digital synths", "hard-hitting", "EDM"],
    },
    "Lo-Fi / Chill Hop": {
        "sonic_refs": ["vinyl crackle", "dusty drum breaks", "warm Rhodes", "jazz-influenced chords", "ambient texture", "laid-back groove"],
        "drums":   "slightly off-beat chopped drum breaks, soft kick, snappy rimshot, lo-fi texture, gentle swing",
        "texture": "warm vintage keys, jazz-influenced chord melodies, ambient pads, vinyl noise and texture",
        "mix":     "deliberately lo-fi — warm, slightly muffled, natural vinyl character, not bright or crisp",
        "forbidden": ["trap", "808s", "modern crisp production", "four-on-the-floor", "EDM", "bright high-end", "punchy"],
    },
    "House": {
        "sonic_refs": ["four-on-the-floor kick", "open hi-hats", "piano chord stabs", "sub bass line", "vocal chops", "soulful energy"],
        "drums":   "four-on-the-floor kick, open hi-hats on offbeats, claps on 2 and 4, driving constant rhythm",
        "texture": "warm piano chord stabs, synth pads, bass line, soulful vocal elements",
        "mix":     "clear sub bass, bright punchy kick, wide stereo field, energetic mix",
        "forbidden": ["trap", "808 slides", "dark ominous", "boom bap", "hip-hop breaks", "lo-fi"],
    },
    "Gospel": {
        "sonic_refs": ["choir harmonies", "Hammond organ", "soulful piano", "powerful snares", "worship energy", "call-and-response"],
        "drums":   "powerful snares, driving hi-hats, gospel groove, building energy, choir-driven dynamics",
        "texture": "Hammond organ, piano runs, choir harmonies, strings for swells, rich vocal layers",
        "mix":     "room-filling, warm powerful low-mids, vocal space for choir, wide and open sound",
        "forbidden": ["trap 808s", "dark ominous", "minimalist", "hard-hitting street energy", "EDM"],
    },
    "Reggaeton / Dancehall": {
        "sonic_refs": ["dembow rhythm", "Latin percussion", "reggae-influenced bass", "syncopated hi-hats", "Caribbean energy", "dancehall riddim"],
        "drums":   "dembow pattern (kick on 1 and and-of-2), rimshot, offbeat hi-hats, shakers, Latin percussion layers",
        "texture": "reggaeton synth lines, tropical melodic hooks, bass-forward arrangement, danceable energy",
        "mix":     "punchy kick and bass, warm mid-range, danceable dynamics, clear percussion",
        "forbidden": ["trap 808 slides", "boom bap", "dark ominous", "heavy distortion", "four-on-the-floor"],
    },
    "Funk": {
        "sonic_refs": ["slap bass", "syncopated guitar chords", "tight drum groove", "brass stabs", "wah-wah", "the one"],
        "drums":   "tight kick on the one, syncopated snare, hi-hat chops, ghost notes, pocket groove",
        "texture": "slap bass, clipped rhythm guitar, brass stabs, organ fills, syncopated layers",
        "mix":     "punchy low-mids, clear bass presence, crisp mid-range, breathing dynamics, not over-compressed",
        "forbidden": ["trap", "808 subs", "dark ominous", "EDM", "modern pop", "lo-fi"],
    },
    "Country / Country Pop": {
        "sonic_refs": ["acoustic guitar", "steel guitar or fiddle", "twang", "Nashville sound", "storytelling energy", "country-trap crossover"],
        "drums":   "live-feel kick and snare, shuffle hi-hat, driving rhythm, natural acoustic feel",
        "texture": "acoustic guitar rhythm, steel guitar or fiddle lines, piano, layered vocals, organic feel",
        "mix":     "warm natural sound, guitar-forward, vocal clarity, open dynamics, Nashville polish",
        "forbidden": ["808 trap", "dark ominous", "EDM", "house", "heavy distortion"],
    },
    "Jazz": {
        "sonic_refs": ["extended chord voicings", "swing feel", "walking bass", "dynamic range", "9ths and 11ths", "improvisation space"],
        "drums":   "swing hi-hat pattern, ride cymbal, brushes or sticks, ghost notes, natural dynamics",
        "texture": "piano voicings with extensions, walking bass, horns or vibraphone, space in the arrangement",
        "mix":     "natural acoustic space, balanced open dynamics, not over-compressed, wide dynamic range",
        "forbidden": ["808s", "trap", "EDM", "four-on-the-floor", "heavy compression", "modern pop production"],
    },
}


# ── Music theory ────────────────────────────────────────────────────────────────
_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
_ENHARMONIC = {
    'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#',
    'Cb': 'B', 'Fb': 'E', 'E#': 'F', 'B#': 'C',
}
_SCALE_IV = {
    'Major': [0, 2, 4, 5, 7, 9, 11],
    'Minor': [0, 2, 3, 5, 7, 8, 10],
}
_DEGREES = {
    'Major': ['1', '2', '3', '4', '5', '6', '7'],
    'Minor': ['1', '2', 'b3', '4', '5', 'b6', 'b7'],
}
_CHORD_Q = {
    'Major': ['maj', 'min', 'min', 'maj', 'maj', 'min', 'dim'],
    'Minor': ['min', 'dim', 'maj', 'min', 'min', 'maj', 'maj'],
}
_NUMERALS = {
    'Major': ['I',  'ii',  'iii', 'IV', 'V',  'vi', 'vii°'],
    'Minor': ['i',  'ii°', 'III', 'iv', 'v',  'VI', 'VII' ],
}
_TRIAD = {'maj': [0, 4, 7], 'min': [0, 3, 7], 'dim': [0, 3, 6]}
_CHORD_SUFFIX = {'maj': '', 'min': 'm', 'dim': '°'}

# ── Dissonance / tension tiers per scale degree ────────────────────────────────
# Tonic function → stable | Pre-dominant / Dominant → tension | Diminished → dissonant
_CHORD_TENSION = {
    'Major': ['stable', 'tension', 'stable', 'tension', 'tension', 'stable', 'dissonant'],
    'Minor': ['stable', 'dissonant', 'stable', 'tension', 'tension', 'stable', 'tension'],
}
_TENSION_COLOR = {'stable': '#34d399', 'tension': '#fbbf24', 'dissonant': '#f87171'}
_TENSION_LABEL = {'stable': 'stable', 'tension': 'tension', 'dissonant': 'dissonant'}

# ── Frequency clash detection bands ──────────────────────────────────────────
# (lo_hz, hi_hz, band_name, range_label, instrument_hint)
_FREQ_BANDS = [
    (20,    60,    "Sub-bass",   "20–60Hz",    "808 sub / sub layer"),
    (60,    200,   "Bass",       "60–200Hz",   "kick body / bass notes"),
    (200,   400,   "Upper bass", "200–400Hz",  "bass warmth / kick punch"),
    (400,   800,   "Low-mid",    "400–800Hz",  "body / classic mud zone"),
    (800,   2000,  "Mid",        "800Hz–2kHz", "vocal body / synth presence"),
    (2000,  4000,  "Upper-mid",  "2–4kHz",     "attack / snap / harshness zone"),
    (4000,  8000,  "High-mid",   "4–8kHz",     "snare crack / hi-hat body"),
    (8000,  20000, "Air",        "8–20kHz",    "air / shimmer"),
]

# ── Krumhansl-Schmuckler tonal hierarchy profiles ─────────────────────────────
# Major/minor vectors from Krumhansl & Kessler (1982). Each value is the
# perceived stability of a pitch class relative to the tonic.
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

THEORY_PROGRESSIONS = {
    "Rap": {
        "Minor": [
            {"name": "Dark Trap",    "degrees": [0, 6, 5, 6], "feel": "Ominous, hard-hitting"},
            {"name": "Melodic Loop", "degrees": [0, 5, 2, 6], "feel": "Cinematic, tension-heavy"},
            {"name": "Street Flex",  "degrees": [0, 3, 6, 5], "feel": "Raw gritty loop energy"},
        ],
        "Major": [
            {"name": "Triumphant",   "degrees": [0, 4, 5, 3], "feel": "Anthem, victorious feel"},
            {"name": "Bounce",       "degrees": [0, 3, 4, 3], "feel": "High energy, summer vibe"},
        ],
    },
    "Hip-Hop": {
        "Minor": [
            {"name": "Boom Bap",     "degrees": [0, 3, 4, 0], "feel": "Classic, soulful loop"},
            {"name": "Cinematic",    "degrees": [0, 6, 2, 5], "feel": "Wide, dramatic movement"},
        ],
        "Major": [
            {"name": "Soul Chop",    "degrees": [0, 3, 4, 5], "feel": "Warm, sample-flip energy"},
            {"name": "Triumphant",   "degrees": [0, 4, 5, 3], "feel": "Uplift and momentum"},
        ],
    },
    "R&B": {
        "Minor": [
            {"name": "Neo-Soul",     "degrees": [0, 3, 6, 2], "feel": "Smooth, emotional depth"},
            {"name": "2-5-1",        "degrees": [1, 4, 0, 5], "feel": "Jazz-influenced, lush"},
        ],
        "Major": [
            {"name": "Lover Loop",   "degrees": [0, 5, 3, 4], "feel": "Romantic, smooth groove"},
            {"name": "Classic R&B",  "degrees": [0, 2, 3, 4], "feel": "Uplifting, warm"},
        ],
    },
    "Old School R&B / Hip-Hop": {
        "Minor": [
            {"name": "MPC Chop",     "degrees": [0, 3, 6, 5], "feel": "Dusty, warm loop"},
            {"name": "Soul Loop",    "degrees": [0, 2, 5, 4], "feel": "Vinyl-textured groove"},
        ],
        "Major": [
            {"name": "Dusty Funk",   "degrees": [0, 3, 4, 5], "feel": "Old school bounce"},
        ],
    },
    "Pop": {
        "Major": [
            {"name": "Four Chord",   "degrees": [0, 4, 5, 3], "feel": "Radio-ready, catchy"},
            {"name": "Hook Machine", "degrees": [0, 5, 3, 4], "feel": "Anthemic, singalong"},
            {"name": "Ascending",    "degrees": [0, 1, 3, 4], "feel": "Bright, building energy"},
        ],
        "Minor": [
            {"name": "Dark Pop",     "degrees": [0, 6, 5, 6], "feel": "Moody, intense"},
            {"name": "Alt Pop",      "degrees": [0, 5, 2, 6], "feel": "Emotional, dramatic"},
        ],
    },
    "Alternative Rock": {
        "Minor": [
            {"name": "Power Riff",   "degrees": [0, 6, 5, 3], "feel": "Driving, raw energy"},
            {"name": "Alt Anthem",   "degrees": [0, 2, 5, 4], "feel": "Distorted, emotional"},
        ],
        "Major": [
            {"name": "Rock Anthem",  "degrees": [0, 4, 5, 3], "feel": "Stadium, powerful"},
            {"name": "Alt Bounce",   "degrees": [0, 1, 3, 4], "feel": "Energetic, melodic"},
        ],
    },
    "Drill": {
        "Minor": [
            {"name": "Dark Loop",    "degrees": [0, 5, 3, 5], "feel": "Ominous circular trap loop"},
            {"name": "UK Drill",     "degrees": [0, 6, 5, 3], "feel": "Descending dark energy"},
            {"name": "Chicago Drill","degrees": [0, 5, 6, 3], "feel": "Dark with a tense lift"},
        ],
    },
    "Afrobeats": {
        "Major": [
            {"name": "Afro Groove",  "degrees": [0, 4, 5, 3], "feel": "Uplifting dance energy"},
            {"name": "Naija Feel",   "degrees": [0, 2, 4, 5], "feel": "Melodic West African lift"},
        ],
        "Minor": [
            {"name": "Afro Minor",   "degrees": [0, 5, 3, 6], "feel": "Warm melancholic groove"},
            {"name": "Afropop",      "degrees": [0, 3, 5, 4], "feel": "Danceable minor energy"},
        ],
    },
    "Neo-Soul": {
        "Minor": [
            {"name": "The Groove",   "degrees": [0, 3, 2, 5], "feel": "Deep soulful pocket"},
            {"name": "Jazz Soul",    "degrees": [1, 4, 0, 5], "feel": "Jazz-influenced resolution"},
        ],
        "Major": [
            {"name": "Warmth",       "degrees": [0, 2, 5, 4], "feel": "Organic uplift"},
            {"name": "Soulful",      "degrees": [0, 5, 3, 4], "feel": "Smooth flowing motion"},
        ],
    },
    "Lo-Fi / Chill Hop": {
        "Minor": [
            {"name": "Late Night",   "degrees": [0, 5, 3, 6], "feel": "Rainy night loop"},
            {"name": "Rainy Day",    "degrees": [0, 3, 2, 5], "feel": "Melancholic cozy drift"},
        ],
        "Major": [
            {"name": "Sunny Loop",   "degrees": [0, 4, 5, 3], "feel": "Warm afternoon groove"},
            {"name": "Dusty",        "degrees": [0, 5, 3, 4], "feel": "Vintage mellow ease"},
        ],
    },
    "House": {
        "Minor": [
            {"name": "Deep House",   "degrees": [0, 5, 3, 6], "feel": "Underground groove loop"},
            {"name": "Soulful House","degrees": [0, 3, 5, 4], "feel": "Emotional dance floor lift"},
        ],
        "Major": [
            {"name": "Classic House","degrees": [0, 4, 5, 3], "feel": "Euphoric dance floor anthem"},
            {"name": "Chicago House","degrees": [0, 5, 4, 3], "feel": "Driving soulful energy"},
        ],
    },
    "Gospel": {
        "Major": [
            {"name": "Sunday Service","degrees": [0, 4, 5, 4], "feel": "Praise and worship lift"},
            {"name": "Praise Break", "degrees": [0, 3, 4, 5], "feel": "Building congregation energy"},
        ],
        "Minor": [
            {"name": "Worship",      "degrees": [0, 5, 6, 3], "feel": "Intimate altar presence"},
            {"name": "Altar Call",   "degrees": [0, 3, 5, 4], "feel": "Deep spiritual resolve"},
        ],
    },
    "Reggaeton / Dancehall": {
        "Minor": [
            {"name": "Dembow",       "degrees": [0, 5, 6, 3], "feel": "Classic Latin street energy"},
            {"name": "Dancehall",    "degrees": [0, 3, 5, 4], "feel": "Caribbean riddim bounce"},
        ],
        "Major": [
            {"name": "Party Mode",   "degrees": [0, 4, 5, 3], "feel": "Tropical dance floor heat"},
        ],
    },
    "Funk": {
        "Major": [
            {"name": "The One",      "degrees": [0, 1, 4, 3], "feel": "Syncopated pocket groove"},
            {"name": "Groove Machine","degrees": [0, 3, 4, 0], "feel": "Driving circular funk"},
        ],
        "Minor": [
            {"name": "Dark Funk",    "degrees": [0, 3, 4, 5], "feel": "Gritty bass-heavy energy"},
            {"name": "Slap Bass",    "degrees": [0, 5, 3, 4], "feel": "Smooth low-end driven"},
        ],
    },
    "Country / Country Pop": {
        "Major": [
            {"name": "Three Chord",  "degrees": [0, 3, 4, 3], "feel": "Classic country simplicity"},
            {"name": "Nashville",    "degrees": [0, 4, 5, 4], "feel": "Polished country anthem"},
            {"name": "Country Pop",  "degrees": [0, 5, 3, 4], "feel": "Crossover radio-ready"},
        ],
        "Minor": [
            {"name": "Dark Country", "degrees": [0, 5, 6, 3], "feel": "Country-trap moody tone"},
        ],
    },
    "Jazz": {
        "Major": [
            {"name": "ii-V-I",       "degrees": [1, 4, 0, 5], "feel": "Classic jazz resolution"},
            {"name": "Turnaround",   "degrees": [0, 4, 5, 3], "feel": "Smooth harmonic motion"},
        ],
        "Minor": [
            {"name": "Minor Blues",  "degrees": [0, 3, 4, 5], "feel": "Brooding jazz feel"},
            {"name": "Modal",        "degrees": [0, 2, 5, 4], "feel": "Open spacious introspection"},
        ],
    },
}


def _norm(note: str) -> str:
    return _ENHARMONIC.get(note, note)


def _parse_key(key_str: str):
    if not key_str or key_str in ('—', 'Unknown', ''):
        return 'C', 'Major'
    parts = key_str.strip().split()
    root = _norm(parts[0]) if parts else 'C'
    if root not in _NOTES:
        root = 'C'
    mode = parts[1].capitalize() if len(parts) > 1 else 'Major'
    if mode not in _SCALE_IV:
        mode = 'Major'
    return root, mode


def _build_scale(root: str, mode: str) -> list:
    idx = _NOTES.index(_norm(root))
    return [_NOTES[(idx + i) % 12] for i in _SCALE_IV[mode]]


def _build_chords(root: str, mode: str) -> list:
    scale = _build_scale(root, mode)
    chords = []
    for i, note in enumerate(scale):
        q = _CHORD_Q[mode][i]
        ni = _NOTES.index(note)
        notes = [_NOTES[(ni + iv) % 12] for iv in _TRIAD[q]]
        chords.append({
            'numeral': _NUMERALS[mode][i],
            'name': f"{note}{_CHORD_SUFFIX[q]}",
            'quality': q,
            'notes': notes,
            'root': note,
            'degree': i,
        })
    return chords


def detect_frequency_clashes(y: np.ndarray, sr: int) -> list:
    """
    Identify spectrally congested frequency bands.

    Computes mean energy per band, smooths the envelope with a 3-band
    window, then flags bands whose energy exceeds 1.45x their smoothed
    neighborhood AND clears a minimum absolute energy floor. Returns
    up to 3 flagged bands sorted by congestion severity.
    """
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)

    band_energies = []
    for lo, hi, *_ in _FREQ_BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        e = float(S[mask].mean()) if mask.sum() > 0 else 0.0
        band_energies.append(e)

    arr = np.array(band_energies)
    smoothed = np.array([arr[max(0, i - 1):i + 2].mean() for i in range(len(arr))])
    ratio = arr / (smoothed + 1e-9)
    mean_e = arr.mean()

    clashes = []
    for i, (lo, hi, name, range_label, hint) in enumerate(_FREQ_BANDS):
        if ratio[i] > 1.45 and arr[i] > mean_e * 0.5:
            clashes.append({
                "band":  name,
                "range": range_label,
                "hint":  hint,
                "ratio": round(float(ratio[i]), 2),
            })

    clashes.sort(key=lambda x: x["ratio"], reverse=True)
    return clashes[:3]


def _ks_detect_key(y: np.ndarray, sr: int) -> tuple[str, float]:
    """
    Krumhansl-Schmuckler key detection via Pearson correlation.

    Uses chroma_cens (energy-normalized, more robust than cqt for K-S) and
    median aggregation across time (more robust than mean against 808s and
    transient noise that would skew a mean chroma vector).

    Returns (key_str, confidence) where confidence is the winning Pearson r
    clamped to [0, 1]. Low values (~< 0.75) indicate an ambiguous or heavily
    chromatic track where the detected key should be treated as advisory.
    """
    chroma = librosa.feature.chroma_cens(y=y, sr=sr)
    vec = np.median(chroma, axis=1)
    _NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    best_r, best_key = -2.0, "C Major"
    for shift in range(12):
        shifted = np.roll(vec, -shift)
        r_maj = float(np.corrcoef(shifted, _KS_MAJOR)[0, 1])
        r_min = float(np.corrcoef(shifted, _KS_MINOR)[0, 1])
        if np.isnan(r_maj):
            r_maj = 0.0
        if np.isnan(r_min):
            r_min = 0.0
        note = _NOTE_NAMES[shift]
        if r_maj > best_r:
            best_r, best_key = r_maj, f"{note} Major"
        if r_min > best_r:
            best_r, best_key = r_min, f"{note} Minor"
    return best_key, round(max(0.0, min(1.0, best_r)), 3)


def _relative_key(root: str, mode: str) -> str:
    idx = _NOTES.index(_norm(root))
    if mode == 'Major':
        return f"{_NOTES[(idx + 9) % 12]} Minor"
    return f"{_NOTES[(idx + 3) % 12]} Major"


def _piano_html(scale_notes: set, chord_notes: set) -> str:
    WHITE = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
    BLACK = [('C#', 27), ('D#', 67), ('F#', 147), ('G#', 187), ('A#', 227)]
    W, WH, BW, BH = 40, 120, 26, 76

    def colors(note, is_black):
        if note in chord_notes:
            return ('#1d4ed8' if is_black else '#60a5fa', '#ffffff', '#1e40af')
        if note in scale_notes:
            return ('#6d28d9' if is_black else '#a78bfa', '#ffffff', '#5b21b6')
        return (
            '#0f172a' if is_black else '#e2e8f0',
            '#64748b' if is_black else '#475569',
            '#1e293b' if is_black else '#cbd5e1',
        )

    total_w = 2 * 7 * W + 4
    parts = [
        f'<div style="position:relative;width:{total_w}px;height:{WH + 22}px;'
        f'background:#020617;border-radius:8px;padding:11px 2px;'
        f'border:1px solid #1e293b;margin:0.5rem 0;">'
    ]

    for oct in range(2):
        xo = oct * 7 * W + 2
        for i, note in enumerate(WHITE):
            x = xo + i * W
            bg, tc, bc = colors(note, False)
            label = note if (note in scale_notes or note in chord_notes) else ''
            parts.append(
                f'<div style="position:absolute;left:{x}px;top:11px;width:{W - 2}px;height:{WH}px;'
                f'background:{bg};border:1px solid {bc};border-radius:0 0 5px 5px;'
                f'display:flex;align-items:flex-end;justify-content:center;padding-bottom:7px;'
                f'font-size:8px;font-weight:700;color:{tc};font-family:sans-serif;">{label}</div>'
            )
        for note, xr in BLACK:
            x = xo + xr
            bg, _, bc = colors(note, True)
            label = note if (note in scale_notes or note in chord_notes) else ''
            parts.append(
                f'<div style="position:absolute;left:{x}px;top:11px;width:{BW}px;height:{BH}px;'
                f'background:{bg};border:1px solid {bc};border-radius:0 0 4px 4px;z-index:2;'
                f'display:flex;align-items:flex-end;justify-content:center;padding-bottom:4px;'
                f'font-size:7px;font-weight:700;color:#fff;font-family:sans-serif;">{label}</div>'
            )

    parts.append('</div>')
    return ''.join(parts)


def genre_context_block(genre: str) -> str:
    ctx = GENRE_CONTEXT.get(genre, GENRE_CONTEXT["Rap"])
    refs = ", ".join(ctx["sonic_refs"])
    forbidden = ", ".join(f"'{t}'" for t in ctx["forbidden"]) if ctx["forbidden"] else "none"
    return (
        f"GENRE RULES — {genre.upper()}:\n"
        f"Sonic references to use: {refs}.\n"
        f"Drums feel: {ctx['drums']}.\n"
        f"Texture feel: {ctx['texture']}.\n"
        f"Mix character: {ctx['mix']}.\n"
        f"Forbidden terms (never use these): {forbidden}.\n"
        f"CRITICAL: Do NOT infer genre from BPM. BPM alone never determines genre.\n\n"
    )


# ── OpenAI client ───────────────────────────────────────────────────────────────
def get_openai_client():
    groq_key = os.environ.get("GROQ_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    if groq_key:
        return OpenAI(api_key=groq_key, base_url=ai_client.GROQ_BASE_URL)
    if openai_key:
        return OpenAI(api_key=openai_key)
    st.error("No API key found. Add GROQ_API_KEY or OPENAI_API_KEY to your .env file.")
    st.stop()


# ── Audio analysis ──────────────────────────────────────────────────────────────
def analyze_audio(file_bytes: bytes, filename: str):
    suffix = ".wav" if filename.lower().endswith(".wav") else ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        y, sr = librosa.load(tmp_path, sr=None, mono=True)
    finally:
        os.unlink(tmp_path)

    # BPM
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.atleast_1d(tempo)[0]), 1)

    # Key detection — Krumhansl-Schmuckler (chroma_cens + Pearson correlation)
    key, key_confidence = _ks_detect_key(y, sr)

    # Frequency band energies via STFT
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    low_mask  = freqs <= 200
    mid_mask  = (freqs > 200) & (freqs <= 4000)
    high_mask = freqs > 4000
    low_e  = float(S[low_mask].sum())
    mid_e  = float(S[mid_mask].sum())
    high_e = float(S[high_mask].sum())
    total_e = low_e + mid_e + high_e + 1e-9
    low_pct  = round(low_e  / total_e * 100, 1)
    mid_pct  = round(mid_e  / total_e * 100, 1)
    high_pct = round(high_e / total_e * 100, 1)

    # Frequency clash detection (reuses existing STFT)
    clashes = detect_frequency_clashes(y, sr)

    # Track duration in seconds
    duration = round(float(len(y) / sr), 1)

    # Spectral centroid (brightness)
    centroid_mean = round(float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()), 0)

    return bpm, key, {
        "low_pct":        low_pct,
        "mid_pct":        mid_pct,
        "high_pct":       high_pct,
        "duration":       duration,
        "centroid_hz":    centroid_mean,
        "key_confidence": key_confidence,
        "clashes":        clashes,
    }


# ── MIDI analysis ───────────────────────────────────────────────────────────────
def analyze_midi(file_bytes: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        midi = pretty_midi.PrettyMIDI(tmp_path)
    finally:
        os.unlink(tmp_path)

    # Tempo — use the first tempo change if available
    tempo_change_times, tempos = midi.get_tempo_changes()
    bpm = round(float(tempos[0]), 1) if len(tempos) > 0 else 120.0

    # Key signature (first one in the file, if present)
    key_sig = None
    if midi.key_signature_changes:
        key_sig = pretty_midi.key_number_to_key_name(
            midi.key_signature_changes[0].key_number
        )

    # Instruments and note counts
    instruments = []
    all_pitches = []
    for inst in midi.instruments:
        name = inst.name.strip() if inst.name.strip() else \
               pretty_midi.program_to_instrument_name(inst.program)
        note_count = len(inst.notes)
        instruments.append({
            "name": name,
            "is_drum": inst.is_drum,
            "note_count": note_count,
        })
        # Drum-track note numbers name drum sounds, not pitches — keep them out of the range
        if not inst.is_drum:
            all_pitches.extend(n.pitch for n in inst.notes)

    # Pitch range across all instruments
    pitch_min = int(min(all_pitches)) if all_pitches else 0
    pitch_max = int(max(all_pitches)) if all_pitches else 0
    pitch_min_name = pretty_midi.note_number_to_name(pitch_min) if all_pitches else "—"
    pitch_max_name = pretty_midi.note_number_to_name(pitch_max) if all_pitches else "—"

    # Total duration
    duration = round(float(midi.get_end_time()), 1)

    return {
        "bpm": bpm,
        "key": key_sig,
        "instruments": instruments,
        "duration": duration,
        "pitch_min": pitch_min,
        "pitch_max": pitch_max,
        "pitch_min_name": pitch_min_name,
        "pitch_max_name": pitch_max_name,
    }


# ── Three-Move advice ───────────────────────────────────────────────────────────
def get_advice(bpm: float, key: str, client: OpenAI, genre: str = "Rap", resolver_injection: str = ""):
    system_prompt = (
        f"{genre_context_block(genre)}"
        + (f"{resolver_injection}\n\n" if resolver_injection else "")
        + "You are The Architect — an elite FL Studio producer and sound designer. "
        "You give precise, actionable advice using the Three-Move Rule: every response "
        "covers exactly three areas in order — Drums, Texture, and Mix. "
        "Each move must be tailored to the specific BPM and key provided, and must end "
        "with either a concrete FL Studio keyboard shortcut (labeled 'Shortcut:') OR a "
        "specific FL Studio stock plugin name and how to use it (labeled 'Plugin:'). "
        "Reference real FL Studio stock plugins like Fruity Peak Controller, Fruity Granulizer, "
        "Fruity Parametric EQ 2, Maximus, Fruity Stereo Enhancer, Fruity Fast Dist, "
        "Fruity Reeverb 2, Fruity Delay 3, Fruity Blood Overdrive, Fruity Flanger, "
        "Fruity Multiband Compressor, Fruity Limiter, Harmor, Sytrus, FLEX, etc. "
        "Reference real FL Studio shortcuts like Alt+U, Ctrl+Q, Shift+drag, etc. "
        "No filler. No generic tips. One shortcut or plugin per move. "
        "Sound like a world-class producer giving a peer a session breakdown."
    )
    user_prompt = (
        f"Genre: {genre}\n"
        f"Analyze this track: BPM = {bpm}, Key = {key}.\n\n"
        "Apply the Three-Move Rule. For each move, give specific advice tied to the BPM "
        "and key, then end with a concrete FL Studio shortcut or stock plugin tip.\n\n"
        "Format your response EXACTLY like this example structure "
        "(use the exact section labels, and end each move with either 'Shortcut:' or 'Plugin:'):\n\n"
        "MOVE 1 — DRUMS:\n"
        "<specific drum advice for the BPM/key>. Shortcut: <real FL Studio shortcut and what it does>\n\n"
        "MOVE 2 — TEXTURE:\n"
        "<specific texture advice for the BPM/key>. Plugin: <FL Studio stock plugin name> — <how to use it>\n\n"
        "MOVE 3 — MIX:\n"
        "<specific mix advice for the BPM/key>. Plugin: <FL Studio stock plugin name> — <how to use it>"
    )
    return ai_client.chat(
        client,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=700, temperature=0.85, task="three_move_advice",
    )


def parse_moves(advice_text: str):
    moves = {}
    sections = [
        ("MOVE 1 — DRUMS", "Drums"),
        ("MOVE 2 — TEXTURE", "Texture"),
        ("MOVE 3 — MIX", "Mix"),
    ]
    for header, label in sections:
        if header + ":" in advice_text:
            after = advice_text.split(header + ":")[1]
            for next_header, _ in sections:
                if next_header + ":" in after:
                    after = after.split(next_header + ":")[0]
            moves[label] = after.strip()
    return moves


# ── Executive Producer Audit ────────────────────────────────────────────────────
def get_beat_grade(bpm: float, key: str, metrics: dict, client: OpenAI, genre: str = "Rap"):
    duration = metrics["duration"]
    low_pct  = metrics["low_pct"]
    mid_pct  = metrics["mid_pct"]
    high_pct = metrics["high_pct"]
    centroid = metrics["centroid_hz"]

    system_prompt = (
        f"{genre_context_block(genre)}"
        "You are an Executive Producer reviewing a track from a session in FL Studio. "
        "You write like a world-class A&R — direct, specific, no filler. "
        "Always use FL Studio terminology. "
        "Reference specific tools like: Piano Roll velocity lanes, "
        "the Fruity Parametric EQ 2 high-shelf, Fruity Limiter ceiling, "
        "Mixer send tracks, the Pattern Block view in the Playlist, "
        "Patcher, Fruity Multiband Compressor, Maximus side-chain, "
        "Fruity Peak Controller, the Step Sequencer velocity buttons, etc. "
        "Your critique must be tied to the actual numbers given. "
        "Never give generic advice."
    )

    user_prompt = (
        f"Track data:\n"
        f"  Genre: {genre}\n"
        f"  BPM: {bpm} | Key: {key} | Duration: {duration}s\n"
        f"  Frequency energy split — Low (kick/bass, ≤200Hz): {low_pct}% | "
        f"Mid (body, 200Hz–4kHz): {mid_pct}% | High (snares/hats, >4kHz): {high_pct}%\n"
        f"  Spectral centroid: {centroid:.0f} Hz\n\n"
        "Give an Executive Producer Audit with EXACTLY this structure and these labels:\n\n"
        "VIBE SCORE: <single integer 1-10>\n"
        "VIBE REASON: <1–2 sentences explaining the score — tie it to genre fit, key, BPM feel, "
        "and whether the energy balance suits the style>\n\n"
        "ARRANGEMENT CRITIQUE:\n"
        "<2–3 sentences. Comment on whether the track duration suggests an intro that's too long "
        f"(typical {genre} track has an 8–16 bar intro at {bpm} BPM, "
        f"that's about {round(8 * (60/bpm) * 4, 1)}–{round(16 * (60/bpm) * 4, 1)} seconds). "
        "Comment on the transition to the hook — does it need more impact? "
        "Give a concrete FL Studio fix using Playlist or Piano Roll terminology.>\n\n"
        "SONIC BALANCE — KICK/BASS:\n"
        "<2 sentences. Based on the low-end percentage, tell me if the kick and bass are clashing "
        "or sitting well. Give a concrete fix using Fruity Parametric EQ 2 or Fruity Multiband Compressor.>\n\n"
        "SONIC BALANCE — HIGH END:\n"
        "<2 sentences. Based on the high-frequency percentage and spectral centroid, tell me if "
        "the snares/hats are too loud, too dull, or balanced. "
        "Give a concrete fix using FL Studio tools.>"
    )

    return ai_client.chat(
        client,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=700, temperature=0.8, task="executive_producer_audit",
    )


def parse_beat_grade(raw: str):
    result = {
        "vibe_score": None,
        "vibe_reason": "",
        "arrangement": "",
        "sonic_kick": "",
        "sonic_high": "",
    }
    lines = raw.splitlines()
    current = None
    buffer = []

    def flush(key):
        if key and buffer:
            result[key] = " ".join(" ".join(buffer).split())

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("VIBE SCORE:"):
            flush(current); buffer = []
            try:
                result["vibe_score"] = int("".join(filter(str.isdigit, stripped.split(":", 1)[1])))
            except Exception:
                result["vibe_score"] = 7
            current = None
        elif stripped.startswith("VIBE REASON:"):
            flush(current); current = "vibe_reason"
            rest = stripped.split(":", 1)[1].strip()
            buffer = [rest] if rest else []
        elif stripped.startswith("ARRANGEMENT CRITIQUE:"):
            flush(current); current = "arrangement"
            rest = stripped.split(":", 1)[1].strip()
            buffer = [rest] if rest else []
        elif stripped.startswith("SONIC BALANCE — KICK/BASS:"):
            flush(current); current = "sonic_kick"
            rest = stripped.split(":", 1)[1].strip()
            buffer = [rest] if rest else []
        elif stripped.startswith("SONIC BALANCE — HIGH END:"):
            flush(current); current = "sonic_high"
            rest = stripped.split(":", 1)[1].strip()
            buffer = [rest] if rest else []
        elif stripped and current:
            buffer.append(stripped)

    flush(current)
    if result["vibe_score"] is None:
        result["vibe_score"] = 7
    return result


# ── MIDI Three-Move advice ──────────────────────────────────────────────────────
def get_midi_advice(midi_data: dict, client: OpenAI, genre: str = "Rap", resolver_injection: str = ""):
    bpm         = midi_data.get("bpm", 120)
    key         = midi_data.get("key") or "Unknown"
    duration    = midi_data.get("duration", 0)
    pitch_low   = midi_data.get("pitch_min_name", "—")
    pitch_high  = midi_data.get("pitch_max_name", "—")
    instruments = midi_data.get("instruments", [])

    inst_lines = []
    for inst in instruments:
        tag = " [DRUMS]" if inst.get("is_drum") else ""
        inst_lines.append(f"  - {inst['name']}{tag}: {inst['note_count']} notes")
    inst_block = "\n".join(inst_lines) if inst_lines else "  - (no instruments detected)"

    system_prompt = (
        (f"{resolver_injection}\n\n" if resolver_injection else "")
        + "You are The Architect — an elite FL Studio producer and sound designer. "
        "You give precise, actionable advice using the Three-Move Rule: every response "
        "covers exactly three areas in order — Drums, Texture, and Mix. "
        "Each move must be tailored to the specific BPM, key, and instrument list provided, "
        "and must end with either a concrete FL Studio keyboard shortcut (labeled 'Shortcut:') "
        "OR a specific FL Studio stock plugin name and how to use it (labeled 'Plugin:'). "
        "Treat the instrument list as the arrangement skeleton — give advice based on what is "
        "actually present. Reference real FL Studio stock plugins like Fruity Peak Controller, "
        "Fruity Granulizer, Fruity Parametric EQ 2, Maximus, Fruity Stereo Enhancer, "
        "Fruity Fast Dist, Fruity Reeverb 2, Fruity Delay 3, Fruity Blood Overdrive, "
        "Fruity Flanger, Fruity Multiband Compressor, Fruity Limiter, Harmor, Sytrus, FLEX, etc. "
        "Reference real FL Studio shortcuts like Alt+U, Ctrl+Q, Shift+drag, etc. "
        "No filler. No generic tips. One shortcut or plugin per move. "
        "Sound like a world-class producer giving a peer a session breakdown. "
        f"{genre_context_block(genre)}"
    )
    user_prompt = (
        f"Genre: {genre}\n"
        f"Analyze this MIDI arrangement:\n"
        f"  BPM: {bpm} | Key: {key} | Duration: {duration}s\n"
        f"  Pitch range: {pitch_low} – {pitch_high}\n"
        f"Instruments present:\n{inst_block}\n\n"
        "Apply the Three-Move Rule. Each move must reference the actual instruments listed above "
        "and be tied to the BPM and key. End each move with a concrete FL Studio shortcut or "
        "stock plugin tip.\n\n"
        "Format your response EXACTLY like this example structure "
        "(use the exact section labels, and end each move with either 'Shortcut:' or 'Plugin:'):\n\n"
        "MOVE 1 — DRUMS:\n"
        "<specific drum advice for the BPM/key/instruments>. Shortcut: <real FL Studio shortcut and what it does>\n\n"
        "MOVE 2 — TEXTURE:\n"
        "<specific texture advice for the BPM/key/instruments>. Plugin: <FL Studio stock plugin name> — <how to use it>\n\n"
        "MOVE 3 — MIX:\n"
        "<specific mix advice for the BPM/key/instruments>. Plugin: <FL Studio stock plugin name> — <how to use it>"
    )
    return ai_client.chat(
        client,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=700, temperature=0.85, task="midi_advice",
    )


# ── Chat function ───────────────────────────────────────────────────────────────
def chat_with_architect(user_message: str, client: OpenAI):
    analysis = st.session_state.analysis
    if analysis:
        beat_grade_ctx = ""
        if analysis.get("beat_grade_raw"):
            beat_grade_ctx = f"\nThe Executive Producer Audit was:\n{analysis['beat_grade_raw']}\n"
        context = (
            f"The user has analyzed a track with these results:\n"
            f"  - BPM: {analysis['bpm']}\n"
            f"  - Key: {analysis['key']}\n"
            f"  - File: {analysis['filename']}\n\n"
            f"The Three-Move advice given was:\n{analysis['advice']}\n"
            f"{beat_grade_ctx}\n"
            "Use this as context when answering follow-up questions about this track."
        )
    else:
        context = "No track has been analyzed yet. Answer general music production questions."

    system_prompt = (
        "You are The Architect — an elite FL Studio producer, sound designer, and music theory expert. "
        "You give concise, precise, actionable answers to music production questions. "
        "When relevant, mention specific FL Studio plugins, shortcuts, or techniques. "
        "Be conversational but expert. No padding.\n\n" + context
    )

    messages = [{"role": "system", "content": system_prompt}]
    for msg in st.session_state.chat_messages:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    return ai_client.chat(client, messages, max_tokens=600, temperature=0.8, task="architect_chat")


# ── Style tracker helpers ────────────────────────────────────────────────────────

def _style_entry_audio(bpm, key, metrics, genre):
    root, mode = _parse_key(key)
    conf = metrics.get("key_confidence")
    clash_bands = [c["band"] for c in metrics.get("clashes", [])]
    return {
        "upload_type":   "audio",
        "bpm":           bpm,
        "key_root":      root,
        "key_mode":      mode,
        "genre":         genre,
        "ks_confidence": conf,
        "clash_bands":   clash_bands,
    }


def _style_entry_midi(midi_data, genre):
    key_str = (midi_data.get("key") or "")
    root, mode = _parse_key(key_str) if key_str else ("?", "?")
    return {
        "upload_type":   "midi",
        "bpm":           float(midi_data.get("bpm", 0)),
        "key_root":      root,
        "key_mode":      mode,
        "genre":         genre,
        "ks_confidence": None,
        "clash_bands":   [],
    }


def _render_style_profile(history: list) -> None:
    if len(history) < 2:
        return

    bpms   = [e["bpm"] for e in history if e["bpm"] > 0]
    roots  = [e["key_root"] for e in history if e["key_root"] not in ("?", "")]
    modes  = [e["key_mode"] for e in history if e["key_mode"] not in ("?", "")]
    genres = [e["genre"] for e in history]
    confs  = [e["ks_confidence"] for e in history if e["ks_confidence"] is not None]
    all_clashes = [b for e in history for b in e["clash_bands"]]

    avg_bpm  = round(sum(bpms) / len(bpms), 1) if bpms else None
    bpm_min  = round(min(bpms), 1) if bpms else None
    bpm_max  = round(max(bpms), 1) if bpms else None
    dom_mode = max(set(modes), key=modes.count) if modes else None
    dom_root = max(set(roots), key=roots.count) if roots else None
    dom_genre = max(set(genres), key=genres.count) if genres else None
    avg_conf = round(sum(confs) / len(confs) * 100) if confs else None
    recurring = [b for b in set(all_clashes) if all_clashes.count(b) >= 2]

    def _row(label, value, color="#94a3b8"):
        return (
            f'<div style="display:flex;justify-content:space-between;'
            f'align-items:baseline;padding:0.25rem 0;'
            f'border-bottom:1px solid #0f172a;">'
            f'<span style="font-size:0.7rem;color:#64748b;text-transform:uppercase;'
            f'letter-spacing:0.05em;">{label}</span>'
            f'<span style="font-size:0.8rem;font-weight:600;color:{color};">{value}</span>'
            f'</div>'
        )

    rows = ""
    if avg_bpm:
        bpm_label = f"{avg_bpm} avg" + (f" · {bpm_min}–{bpm_max}" if bpm_min != bpm_max else "")
        rows += _row("BPM", bpm_label)
    if dom_mode and dom_root:
        rows += _row("Key tendency", f"{dom_root} {dom_mode}", "#a78bfa")
    if dom_genre:
        rows += _row("Genre", dom_genre, "#60a5fa")
    if avg_conf is not None:
        conf_color = "#34d399" if avg_conf >= 90 else "#fbbf24" if avg_conf >= 75 else "#f87171"
        rows += _row("K-S confidence", f"{avg_conf}% avg", conf_color)
    if recurring:
        rows += _row("Recurring clashes", ", ".join(recurring), "#f87171")

    n = len(history)
    st.markdown(
        f'<div style="margin-top:1rem;">'
        f'<div style="font-size:0.75rem;font-weight:700;color:#a78bfa;'
        f'letter-spacing:0.06em;text-transform:uppercase;margin-bottom:0.4rem;">'
        f'📊 Session Profile <span style="color:#475569;font-weight:400;">({n} track{"s" if n != 1 else ""})</span>'
        f'</div>'
        f'<div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;'
        f'padding:0.5rem 0.75rem;">{rows}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Helpers ─────────────────────────────────────────────────────────────────────
def score_tier(score):
    if score >= 8:
        return "hot", "HEAT"
    elif score >= 6:
        return "mid", "SOLID"
    else:
        return "cold", "NEEDS WORK"


def freq_bar_html(label, pct, css_class):
    return (
        f'<div class="freq-bar-label"><span>{label}</span><span>{pct}%</span></div>'
        f'<div class="freq-bar-track">'
        f'<div class="freq-bar-fill {css_class}" style="width:{min(pct, 100)}%"></div>'
        f'</div>'
    )


_perf_log = ai_client.get_logger("melody_maestro.perf")


@st.cache_data(show_spinner=False)
def _lattice_from_midi(midi_bytes: bytes):
    """Pitch-class weights, 1-bar triad estimates and same-bar tritones for the lattice (cached per file).

    Returns None when the file has no pitched notes. Read errors propagate to the caller.
    """
    t0 = time.perf_counter()
    notes = lattice.extract_notes(midi_bytes)
    if not notes.notes:
        return None
    result = lattice.pc_weights(notes.notes), lattice.progression(notes), lattice.bar_tritones(notes)
    # Logged only on a cache miss, so each line is a real uncached measurement
    _perf_log.info(
        "lattice computed (uncached): %.1f ms, %d notes, %d bars, %d chords",
        (time.perf_counter() - t0) * 1000, len(notes.notes), len(notes.bars), len(result[1]),
    )
    return result


def _progression_to_midi_bytes(chords_seq: list, bpm: float = 120.0) -> bytes:
    import io
    bpm = max(float(bpm), 20.0)  # pretty_midi divides by tempo — guard against 0
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    piano = pretty_midi.Instrument(program=0, name="Chords")
    seconds_per_beat = 60.0 / float(bpm)
    bar_dur = 4 * seconds_per_beat
    for i, chord in enumerate(chords_seq):
        t_start = i * bar_dur
        t_end   = t_start + bar_dur * 0.92
        root_semi = _NOTES.index(chord["root"])
        for iv in _TRIAD[chord["quality"]]:
            note = pretty_midi.Note(
                velocity=88,
                pitch=60 + root_semi + iv,
                start=t_start,
                end=t_end,
            )
            piano.notes.append(note)
    pm.instruments.append(piano)
    buf = io.BytesIO()
    pm.write(buf)
    return buf.getvalue()


def _render_pi_audit(resolver_result: dict, genre_result: dict | None = None) -> None:
    rows_html = ""

    # Genre floor policies (context_rule — active when genre matches)
    if genre_result:
        for r in genre_result.get("active", []):
            rows_html += (
                f'<div class="pi-audit-item">'
                f'<span style="color:#a78bfa;min-width:1.2rem;">◆</span>'
                f'<span class="pi-audit-label">{r["audit_label"]}</span>'
                f'<span class="pi-audit-eval">{r["evaluation"]}</span>'
                f'</div>'
            )
        for r in genre_result.get("suspended", []):
            rows_html += (
                f'<div class="pi-audit-item">'
                f'<span style="color:#1e293b;min-width:1.2rem;">—</span>'
                f'<span class="pi-audit-label" style="color:#334155;">{r["audit_label"]}</span>'
                f'<span class="pi-audit-eval" style="color:#334155;">{r["evaluation"]}</span>'
                f'</div>'
            )
        if rows_html:
            rows_html = (
                f'<div style="font-size:0.62rem;color:#64748b;font-weight:700;'
                f'text-transform:uppercase;letter-spacing:0.07em;'
                f'padding:0.3rem 0 0.15rem 0;">Genre Floor</div>'
                + rows_html
                + f'<div style="height:1px;background:#1e293b;margin:0.4rem 0;"></div>'
            )

    # Session coherence policies (violation/pass/suspend)
    session_rows = ""
    for r in resolver_result.get("passed", []):
        session_rows += (
            f'<div class="pi-audit-item">'
            f'<span style="color:#34d399;min-width:1.2rem;">✅</span>'
            f'<span class="pi-audit-label">{r["audit_label"]}</span>'
            f'<span class="pi-audit-eval">{r["evaluation"]}</span>'
            f'</div>'
        )
    for r in resolver_result.get("violations", []):
        session_rows += (
            f'<div class="pi-audit-item">'
            f'<span style="color:#fbbf24;min-width:1.2rem;">⚠️</span>'
            f'<span class="pi-audit-label">{r["audit_label"]}</span>'
            f'<span class="pi-audit-eval">{r["evaluation"]}</span>'
            f'</div>'
        )
    for r in resolver_result.get("suspended", []):
        session_rows += (
            f'<div class="pi-audit-item">'
            f'<span style="color:#334155;min-width:1.2rem;">—</span>'
            f'<span class="pi-audit-label" style="color:#475569;">{r["audit_label"]}</span>'
            f'<span class="pi-audit-eval">{r["evaluation"]}</span>'
            f'</div>'
        )
    if session_rows:
        rows_html += (
            f'<div style="font-size:0.62rem;color:#64748b;font-weight:700;'
            f'text-transform:uppercase;letter-spacing:0.07em;'
            f'padding:0.3rem 0 0.15rem 0;">Session Coherence</div>'
            + session_rows
        )

    st.markdown(
        f'<div class="audit-card" style="margin-top:0;">{rows_html}</div>',
        unsafe_allow_html=True,
    )


def _save_buttons(text: str, filename: str, key_prefix: str = "") -> None:
    col_dl, col_cp, _ = st.columns([1, 1, 6])
    with col_dl:
        st.download_button(
            label="⬇️ Download",
            data=text,
            file_name=filename,
            mime="text/plain",
            key=f"{key_prefix}_download",
        )
    with col_cp:
        safe = text.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")
        btn_id = f"cp-btn-{key_prefix}"
        components.html(
            f"""
            <button id="{btn_id}"
              onclick="navigator.clipboard.writeText(`{safe}`).then(function(){{
                var b=document.getElementById('{btn_id}');
                b.innerText='✅ Copied!';
                setTimeout(function(){{b.innerText='📋 Copy';}},2000);
              }});"
              style="background:#1e293b;color:#94a3b8;border:1px solid #334155;
                     border-radius:6px;padding:5px 14px;font-size:0.82rem;
                     cursor:pointer;font-family:sans-serif;margin-top:2px;">
              📋 Copy
            </button>
            """,
            height=42,
        )


# ── Sidebar chat ────────────────────────────────────────────────────────────────
with st.sidebar:
    selected_genre = st.selectbox(
        "🎵 Genre",
        [
            "Rap", "Hip-Hop", "R&B", "Old School R&B / Hip-Hop", "Pop", "Alternative Rock",
            "Drill", "Afrobeats", "Neo-Soul", "Lo-Fi / Chill Hop", "House", "Gospel",
            "Reggaeton / Dancehall", "Funk", "Country / Country Pop", "Jazz",
        ],
        index=0,
        key="genre"
    )

    st.markdown('<div class="sidebar-header">💬 Ask The Architect</div>', unsafe_allow_html=True)

    analysis = st.session_state.analysis
    if analysis:
        st.markdown(
            f'<div class="sidebar-context">'
            f'Context: <span>{analysis["filename"]}</span><br>'
            f'<span>{analysis["bpm"]} BPM</span> · <span>{analysis["key"]}</span><br>'
            f'Genre: <span>{selected_genre}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-context">No track loaded yet — ask any music production question.</div>',
            unsafe_allow_html=True,
        )

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about your track or anything FL Studio…")
    if user_input:
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner(""):
                client = None
                try:
                    client = get_openai_client()
                    reply = chat_with_architect(user_input, client)
                except Exception as e:
                    reply = f"Sorry, I couldn't reach the AI: {ai_client.log_ai_error('architect_chat', client, e)}"
            st.markdown(reply)

        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    if st.session_state.chat_messages:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    _render_style_profile(st.session_state.style_history)


# ── Main panel ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏛️ The Architect</h1>
    <p>Upload your track. Get elite production advice in three moves.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎵 Audio", "🎹 MIDI", "🎼 Theory"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — AUDIO
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader(
        "Drop an MP3 or WAV file",
        type=["mp3", "wav"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        if st.button("🔄 Re-analyze", key="reanalyze_audio", help="Clear cached results and run fresh AI analysis"):
            st.session_state.analysis = None

        cached = st.session_state.analysis
        if cached is None or cached.get("filename") != uploaded.name or cached.get("genre") != selected_genre:
            with st.spinner("Analyzing audio…"):
                try:
                    file_bytes = uploaded.read()
                    bpm, key, metrics = analyze_audio(file_bytes, uploaded.name)
                except Exception as e:
                    st.error(f"Audio analysis failed: {e}")
                    st.stop()

            _audio_state = build_audio_session_state(bpm, key, metrics, selected_genre, uploaded.name)
            resolver_result = run_resolver(_audio_state)
            genre_result    = run_genre_resolver(_audio_state)
            _combined_injection = "\n\n".join(filter(None, [
                genre_result["injection_text"],
                resolver_result["injection_text"],
            ]))

            client = get_openai_client()
            with st.spinner("The Architect is writing your Three Moves…"):
                try:
                    advice = get_advice(
                        bpm, key, client, genre=selected_genre,
                        resolver_injection=_combined_injection,
                    )
                except Exception as e:
                    ai_client.log_ai_error("three_move_advice", client, e)
                    st.session_state.analysis = {
                        "filename": uploaded.name,
                        "genre": selected_genre,
                        "bpm": bpm, "key": key, "metrics": metrics,
                        "advice": None, "beat_grade_raw": "", "ai_error": True,
                        "resolver_result": resolver_result,
                        "genre_result":    genre_result,
                        "analyzed_at": datetime.datetime.now(),
                    }
                    st.warning("⚠️ The AI service is temporarily unavailable. Click **Re-analyze** to try again.")
                    st.stop()

            with st.spinner("Running Executive Producer Audit…"):
                try:
                    beat_grade_raw = get_beat_grade(bpm, key, metrics, client, genre=selected_genre)
                except Exception as e:
                    ai_client.log_ai_error("executive_producer_audit", client, e)
                    beat_grade_raw = ""

            st.session_state.analysis = {
                "filename":        uploaded.name,
                "genre":           selected_genre,
                "bpm":             bpm,
                "key":             key,
                "metrics":         metrics,
                "advice":          advice,
                "beat_grade_raw":  beat_grade_raw,
                "resolver_result": resolver_result,
                "genre_result":    genre_result,
                "analyzed_at":     datetime.datetime.now(),
            }
            st.session_state.style_history.append(
                _style_entry_audio(bpm, key, metrics, selected_genre)
            )

        analysis = st.session_state.analysis
        bpm     = analysis["bpm"]
        key     = analysis["key"]
        advice  = analysis.get("advice") or ""
        metrics = analysis.get("metrics", {})
        beat_grade_raw = analysis.get("beat_grade_raw", "")
        ai_error = analysis.get("ai_error", False)

        st.audio(uploaded)
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # ── Genre indicator ─────────────────────────────────────────────────────
        _genre_label = analysis.get("genre", "")
        if _genre_label:
            st.markdown(
                f'<div style="margin-bottom:0.75rem;">'
                f'<span style="font-size:0.72rem;font-weight:500;'
                f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
                f'border-radius:999px;padding:0.15rem 0.6rem;'
                f'letter-spacing:0.04em;text-transform:uppercase;">Genre: {_genre_label}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── BPM / Key stat boxes ────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">BPM</div>
                <div class="stat-value">{bpm}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            _kc = metrics.get("key_confidence")
            if _kc is not None:
                _kc_color = "#34d399" if _kc >= 0.90 else "#fbbf24" if _kc >= 0.75 else "#f87171"
                _kc_html = (f'<div style="font-size:0.68rem;color:{_kc_color};'
                            f'margin-top:0.25rem;font-weight:600;letter-spacing:0.03em;">'
                            f'{int(_kc * 100)}% K-S confidence</div>')
            else:
                _kc_html = ""
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Key</div>
                <div class="stat-value">{key}</div>
                {_kc_html}
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        if ai_error:
            st.warning("⚠️ The AI service is temporarily unavailable. Click **Re-analyze** to try again.")
            st.stop()

        # ── Three-Move advice ───────────────────────────────────────────────────
        advice_genre = analysis.get("genre", "")
        analyzed_at = analysis.get("analyzed_at")
        analyzed_at_str = analyzed_at.strftime("%I:%M %p").lstrip("0") if analyzed_at else ""
        st.markdown(
            f'#### 🎯 Three-Move Production Advice'
            f'<span style="margin-left:0.6rem;font-size:0.72rem;font-weight:500;'
            f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
            f'border-radius:999px;padding:0.15rem 0.55rem;vertical-align:middle;'
            f'letter-spacing:0.02em;">Genre: {advice_genre}</span>'
            + (f'<span style="margin-left:0.5rem;font-size:0.72rem;color:#64748b;vertical-align:middle;">'
               f'Last analyzed at {analyzed_at_str}</span>' if analyzed_at_str else ""),
            unsafe_allow_html=True,
        )

        moves = parse_moves(advice)
        icons = {"Drums": "🥁", "Texture": "🌊", "Mix": "🎛️"}
        labels = ["Drums", "Texture", "Mix"]

        if moves:
            for i, label in enumerate(labels, 1):
                content = moves.get(label, "")
                if content:
                    st.markdown(f"""
                    <div class="move-card">
                        <div class="move-title">Move {i} — {icons.get(label, "")} {label}</div>
                        <div class="move-body">{content}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="move-card">
                <div class="move-body">{advice}</div>
            </div>
            """, unsafe_allow_html=True)

        _save_buttons(
            f"Three-Move Production Advice\nGenre: {advice_genre}\n\n{advice}",
            "three_move_advice.txt",
            "tab1_moves",
        )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # ── Executive Producer Audit ────────────────────────────────────────────
        st.markdown(
            f'#### 🎤 Executive Producer Audit'
            f'<span style="margin-left:0.6rem;font-size:0.72rem;font-weight:500;'
            f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
            f'border-radius:999px;padding:0.15rem 0.55rem;vertical-align:middle;'
            f'letter-spacing:0.02em;">Genre: {advice_genre}</span>',
            unsafe_allow_html=True,
        )

        if beat_grade_raw:
            grade = parse_beat_grade(beat_grade_raw)
            score = grade["vibe_score"] or 7
            tier, tag_label = score_tier(score)

            left_col, right_col = st.columns([1, 2])

            with left_col:
                st.markdown(f"""
                <div class="vibe-score-box">
                    <div class="vibe-score-label">Vibe Score</div>
                    <div class="vibe-score-number {tier}">{score}<span style="font-size:1.4rem;font-weight:400;color:#475569">/10</span></div>
                    <div><span class="vibe-score-tag {tier}">{tag_label}</span></div>
                    <div class="vibe-reason">{grade["vibe_reason"]}</div>
                </div>
                """, unsafe_allow_html=True)

                if metrics:
                    bars_html = (
                        '<div class="audit-card" style="margin-top:0;">'
                        '<div class="audit-card-title sonic">Frequency Balance</div>'
                        '<div class="freq-bar-wrap">'
                        + freq_bar_html("Low (Kick/Bass ≤200Hz)", metrics["low_pct"], "low")
                        + freq_bar_html("Mid (Body 200Hz–4kHz)", metrics["mid_pct"], "mid")
                        + freq_bar_html("High (Snares/Hats >4kHz)", metrics["high_pct"], "high")
                        + f'<div style="font-size:0.7rem;color:#475569;margin-top:0.4rem;">Centroid: {metrics["centroid_hz"]:.0f} Hz · Duration: {metrics["duration"]}s</div>'
                        + '</div></div>'
                    )
                    st.markdown(bars_html, unsafe_allow_html=True)

                _clashes = metrics.get("clashes", [])
                if _clashes:
                    _clash_rows = ""
                    for _cl in _clashes:
                        _clash_rows += (
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:baseline;padding:0.3rem 0;'
                            f'border-bottom:1px solid #0f172a;">'
                            f'<span style="color:#f87171;font-size:0.78rem;font-weight:700;">'
                            f'{_cl["band"]}</span>'
                            f'<span style="color:#64748b;font-size:0.72rem;">'
                            f'{_cl["range"]}</span>'
                            f'</div>'
                            f'<div style="font-size:0.7rem;color:#475569;'
                            f'padding-bottom:0.3rem;">{_cl["hint"]}</div>'
                        )
                    st.markdown(
                        f'<div class="audit-card" style="margin-top:0;">'
                        f'<div class="audit-card-title sonic" style="color:#f87171;">'
                        f'⚠ Congested Bands</div>{_clash_rows}</div>',
                        unsafe_allow_html=True,
                    )
                elif metrics:
                    st.markdown(
                        '<div class="audit-card" style="margin-top:0;">'
                        '<div class="audit-card-title sonic" style="color:#34d399;">'
                        '✓ No Congested Bands</div>'
                        '<div style="font-size:0.78rem;color:#64748b;">Spectral energy '
                        'is distributed without major buildup zones.</div></div>',
                        unsafe_allow_html=True,
                    )

            with right_col:
                if grade["arrangement"]:
                    st.markdown(f"""
                    <div class="audit-card">
                        <div class="audit-card-title arrangement">📐 Arrangement Critique</div>
                        <div class="audit-card-body">{grade["arrangement"]}</div>
                    </div>
                    """, unsafe_allow_html=True)

                if grade["sonic_kick"]:
                    st.markdown(f"""
                    <div class="audit-card">
                        <div class="audit-card-title sonic">🔊 Sonic Balance — Kick &amp; Bass</div>
                        <div class="audit-card-body">{grade["sonic_kick"]}</div>
                    </div>
                    """, unsafe_allow_html=True)

                if grade["sonic_high"]:
                    st.markdown(f"""
                    <div class="audit-card">
                        <div class="audit-card-title sonic">✨ Sonic Balance — High End</div>
                        <div class="audit-card-body">{grade["sonic_high"]}</div>
                    </div>
                    """, unsafe_allow_html=True)

            _save_buttons(
                f"Executive Producer Audit\nGenre: {advice_genre}\n\n{beat_grade_raw}",
                "executive_producer_audit.txt",
                "tab1_audit",
            )

        else:
            st.info("Executive Producer Audit could not be generated for this track.")

        _rr = analysis.get("resolver_result")
        _gr = analysis.get("genre_result")
        if _rr:
            _vcount  = len(_rr.get("violations", []))
            _pcount  = len(_rr.get("passed", []))
            _acount  = len((_gr or {}).get("active", []))
            _label   = f"🔍 Pi Script — Policy Audit ({_acount} genre floor active, {_pcount} passed" + (f", {_vcount} flagged" if _vcount else "") + ")"
            with st.expander(_label, expanded=_vcount > 0):
                _render_pi_audit(_rr, genre_result=_gr)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        with st.expander("Raw GPT responses"):
            st.text("── Three-Move Advice ──\n" + advice)
            if beat_grade_raw:
                st.text("\n── Executive Producer Audit ──\n" + beat_grade_raw)

    else:
        if st.session_state.analysis is not None:
            st.session_state.analysis = None

        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; color: #475569;">
            <div style="font-size:3rem; margin-bottom:1rem;">🎵</div>
            <div style="font-size:1rem;">Upload an MP3 or WAV to begin.</div>
            <div style="font-size:0.8rem; margin-top:0.5rem; color:#334155;">
                Supports files up to ~50 MB · Analysis takes ~5 seconds
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MIDI
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    midi_file = st.file_uploader(
        "Drop a MIDI file",
        type=["mid", "midi"],
        label_visibility="collapsed",
        key="midi_uploader",
    )

    if midi_file is not None:
        if st.button("🔄 Re-analyze", key="reanalyze_midi", help="Clear cached results and run fresh AI analysis"):
            st.session_state.midi_analysis = None

        cached_midi = st.session_state.midi_analysis
        if cached_midi is None or cached_midi.get("filename") != midi_file.name or cached_midi.get("genre") != selected_genre:
            with st.spinner("Parsing MIDI file…"):
                try:
                    midi_data = analyze_midi(midi_file.read())
                except Exception as e:
                    st.error(f"MIDI analysis failed: {e}")
                    st.stop()

            _midi_state = build_midi_session_state(midi_data, selected_genre, midi_file.name)
            midi_resolver_result = run_resolver(_midi_state)
            midi_genre_result    = run_genre_resolver(_midi_state)
            _midi_combined_injection = "\n\n".join(filter(None, [
                midi_genre_result["injection_text"],
                midi_resolver_result["injection_text"],
            ]))

            midi_ai_error = False
            with st.spinner("The Architect is writing your Three Moves…"):
                client = None
                try:
                    client = get_openai_client()
                    midi_advice = get_midi_advice(
                        midi_data, client, genre=selected_genre,
                        resolver_injection=_midi_combined_injection,
                    )
                except Exception as e:
                    ai_client.log_ai_error("midi_advice", client, e)
                    midi_advice = ""
                    midi_ai_error = True

            st.session_state.midi_analysis = {
                "filename":        midi_file.name,
                "genre":           selected_genre,
                "midi_data":       midi_data,
                "midi_bytes":      midi_file.getvalue(),
                "advice":          midi_advice,
                "ai_error":        midi_ai_error,
                "resolver_result": midi_resolver_result,
                "genre_result":    midi_genre_result,
                "analyzed_at":     datetime.datetime.now(),
            }
            st.session_state.style_history.append(
                _style_entry_midi(midi_data, selected_genre)
            )

        m      = st.session_state.midi_analysis
        md     = m["midi_data"]
        advice = m.get("advice", "")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # ── Genre indicator ─────────────────────────────────────────────────────
        _midi_genre_label = m.get("genre", "")
        if _midi_genre_label:
            st.markdown(
                f'<div style="margin-bottom:0.75rem;">'
                f'<span style="font-size:0.72rem;font-weight:500;'
                f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
                f'border-radius:999px;padding:0.15rem 0.6rem;'
                f'letter-spacing:0.04em;text-transform:uppercase;">Genre: {_midi_genre_label}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── Stat boxes: BPM, Duration, Key, Pitch Range ──────────────────────
        key_display = md["key"] if md["key"] else "—"
        pitch_range_display = (
            f'{md["pitch_min_name"]} – {md["pitch_max_name"]}'
            if md["pitch_min_name"] != "—" else "—"
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">BPM</div>
                <div class="stat-value">{md["bpm"]}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Duration</div>
                <div class="stat-value">{md["duration"]}s</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Key Signature</div>
                <div class="stat-value-sm">{key_display}</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-label">Pitch Range</div>
                <div class="stat-value-sm">{pitch_range_display}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # ── Instrument list ──────────────────────────────────────────────────
        st.markdown("#### 🎹 Instruments")

        if md["instruments"]:
            rows_html = ""
            for inst in md["instruments"]:
                drum_badge = '<span class="midi-drum-badge">DRUMS</span>' if inst["is_drum"] else ""
                rows_html += (
                    f'<div class="midi-inst-row">'
                    f'<span><span class="midi-inst-name">{inst["name"]}</span>{drum_badge}</span>'
                    f'<span class="midi-inst-notes">{inst["note_count"]:,} notes</span>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="audit-card" style="padding:0.8rem 1.2rem;">{rows_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("No instrument tracks found in this MIDI file.")

        # ── Three-Move advice ────────────────────────────────────────────────
        if m.get("ai_error"):
            st.warning(
                "⚠️ The AI service is temporarily unavailable, so there's no Three-Move advice "
                "for this file. The MIDI analysis above is unaffected. Click **Re-analyze** to try again."
            )
        if advice:
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            midi_genre = m.get("genre", "")
            midi_analyzed_at = m.get("analyzed_at")
            midi_analyzed_at_str = midi_analyzed_at.strftime("%-I:%M %p") if midi_analyzed_at else ""
            st.markdown(
                f'#### 🎯 Three-Move Production Advice'
                f'<span style="margin-left:0.6rem;font-size:0.72rem;font-weight:500;'
                f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
                f'border-radius:999px;padding:0.15rem 0.55rem;vertical-align:middle;'
                f'letter-spacing:0.02em;">Genre: {midi_genre}</span>'
                + (f'<span style="margin-left:0.5rem;font-size:0.72rem;color:#64748b;vertical-align:middle;">'
                   f'Last analyzed at {midi_analyzed_at_str}</span>' if midi_analyzed_at_str else ""),
                unsafe_allow_html=True,
            )

            moves = parse_moves(advice)
            icons  = {"Drums": "🥁", "Texture": "🌊", "Mix": "🎛️"}
            labels = ["Drums", "Texture", "Mix"]

            if moves:
                for i, label in enumerate(labels, 1):
                    content = moves.get(label, "")
                    if content:
                        st.markdown(f"""
                        <div class="move-card">
                            <div class="move-title">Move {i} — {icons.get(label, "")} {label}</div>
                            <div class="move-body">{content}</div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="move-card">
                    <div class="move-body">{advice}</div>
                </div>
                """, unsafe_allow_html=True)

            _save_buttons(
                f"Three-Move Production Advice (MIDI)\nGenre: {midi_genre}\n\n{advice}",
                "three_move_advice_midi.txt",
                "tab2_moves",
            )

        _mrr = m.get("resolver_result")
        _mgr = m.get("genre_result")
        if _mrr:
            _mvcount = len(_mrr.get("violations", []))
            _mpcount = len(_mrr.get("passed", []))
            _macount = len((_mgr or {}).get("active", []))
            _mlabel  = f"🔍 Pi Script — Policy Audit ({_macount} genre floor active, {_mpcount} passed" + (f", {_mvcount} flagged" if _mvcount else "") + ")"
            with st.expander(_mlabel, expanded=_mvcount > 0):
                _render_pi_audit(_mrr, genre_result=_mgr)

    else:
        if st.session_state.midi_analysis is not None:
            st.session_state.midi_analysis = None

        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; color: #475569;">
            <div style="font-size:3rem; margin-bottom:1rem;">🎹</div>
            <div style="font-size:1rem;">Upload a .mid or .midi file to inspect it.</div>
            <div style="font-size:0.8rem; margin-top:0.5rem; color:#334155;">
                Extracts BPM · Key · Instruments · Pitch Range · Duration
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — THEORY
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    # ── Determine key source ─────────────────────────────────────────────────
    auto_root, auto_mode = 'C', 'Major'
    detected_from = None

    if st.session_state.analysis:
        k = st.session_state.analysis.get("key", "")
        if k and k not in ('—', 'Unknown'):
            auto_root, auto_mode = _parse_key(k)
            detected_from = st.session_state.analysis.get("filename", "audio")

    if detected_from is None and st.session_state.midi_analysis:
        k = (st.session_state.midi_analysis.get("midi_data") or {}).get("key") or ""
        if k and k not in ('—', 'Unknown'):
            auto_root, auto_mode = _parse_key(k)
            detected_from = st.session_state.midi_analysis.get("filename", "MIDI")

    # ── Key selector ─────────────────────────────────────────────────────────
    c_info, c_root, c_mode = st.columns([3, 1, 1])
    with c_info:
        if detected_from:
            st.markdown(
                f'<div class="sidebar-context">Key auto-detected from '
                f'<span>{detected_from}</span>. Override below if needed.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sidebar-context">No track analyzed yet — '
                'select a key manually below.</div>',
                unsafe_allow_html=True,
            )
    with c_root:
        root_idx = _NOTES.index(auto_root) if auto_root in _NOTES else 0
        t_root = st.selectbox("Root note", _NOTES, index=root_idx, key="theory_root")
    with c_mode:
        t_mode = st.selectbox(
            "Mode", ["Major", "Minor"],
            index=0 if auto_mode == "Major" else 1,
            key="theory_mode",
        )

    # Reset chord selection when key changes
    _tsig = f"{t_root}_{t_mode}"
    if st.session_state.get("_theory_sig") != _tsig:
        st.session_state.theory_chord_idx = None
        st.session_state["_theory_sig"] = _tsig

    # ── Build theory data ─────────────────────────────────────────────────────
    t_scale  = _build_scale(t_root, t_mode)
    t_chords = _build_chords(t_root, t_mode)
    t_degs   = _DEGREES[t_mode]
    t_rel    = _relative_key(t_root, t_mode)

    # ── Key header ────────────────────────────────────────────────────────────
    st.markdown(
        f'<div style="margin:0.5rem 0 0.25rem 0;">'
        f'<span style="font-size:1.6rem;font-weight:800;color:#a78bfa;">'
        f'{t_root} {t_mode}</span>'
        f'<span style="margin-left:0.75rem;font-size:0.8rem;color:#64748b;">'
        f'Relative: {t_rel}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Scale degrees strip (with semitone intervals between notes) ───────────
    interval_parts = []
    for j in range(len(t_scale)):
        interval_parts.append(
            f'<div style="text-align:center;background:#1e1b4b;border:1px solid #4c1d95;'
            f'border-radius:8px;padding:0.4rem 0.6rem;min-width:38px;">'
            f'<div style="font-size:0.6rem;color:#818cf8;font-weight:600;'
            f'letter-spacing:0.05em;">{t_degs[j]}</div>'
            f'<div style="font-size:1rem;color:#a78bfa;font-weight:800;">{t_scale[j]}</div>'
            f'</div>'
        )
        if j < len(t_scale) - 1:
            n1 = _NOTES.index(t_scale[j])
            n2 = _NOTES.index(t_scale[j + 1])
            semis = (n2 - n1) % 12
            interval_parts.append(
                f'<div style="display:flex;align-items:center;padding:0 2px;">'
                f'<div style="font-size:0.65rem;color:#334155;font-weight:600;'
                f'background:#0f172a;border-radius:4px;padding:2px 4px;">'
                f'+{semis}</div></div>'
            )
    st.markdown(
        f'<div style="display:flex;gap:4px;margin:0.5rem 0 0.75rem 0;'
        f'flex-wrap:wrap;align-items:center;">{"".join(interval_parts)}</div>',
        unsafe_allow_html=True,
    )

    # ── Piano keyboard ────────────────────────────────────────────────────────
    sel_idx = st.session_state.theory_chord_idx
    chord_ns = (
        set(t_chords[sel_idx]['notes'])
        if sel_idx is not None and 0 <= sel_idx < 7
        else set()
    )
    st.markdown(_piano_html(set(t_scale), chord_ns), unsafe_allow_html=True)

    # Legend
    st.markdown(
        '<div style="display:flex;gap:1.2rem;margin:0.2rem 0 0.6rem 0;'
        'font-size:0.72rem;color:#94a3b8;">'
        '<span style="display:flex;align-items:center;gap:0.3rem;">'
        '<span style="width:11px;height:11px;background:#a78bfa;border-radius:2px;'
        'display:inline-block;"></span>Scale note</span>'
        '<span style="display:flex;align-items:center;gap:0.3rem;">'
        '<span style="width:11px;height:11px;background:#60a5fa;border-radius:2px;'
        'display:inline-block;"></span>Chord tone</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Diatonic chords ───────────────────────────────────────────────────────
    st.markdown("#### 🎹 Diatonic Chords")
    st.caption("Click a chord to highlight its notes on the piano above.")

    chord_cols = st.columns(7)
    for ci, chord in enumerate(t_chords):
        with chord_cols[ci]:
            is_sel = st.session_state.theory_chord_idx == ci
            if st.button(
                f"{chord['numeral']}  {chord['name']}",
                key=f"chord_{_tsig}_{ci}",
                use_container_width=True,
                type="primary" if is_sel else "secondary",
            ):
                st.session_state.theory_chord_idx = None if is_sel else ci
                st.rerun()
            _ct = _CHORD_TENSION[t_mode][ci]
            st.markdown(
                f'<div class="tension-badge" style="color:{_TENSION_COLOR[_ct]};">'
                f'{_ct}</div>',
                unsafe_allow_html=True,
            )

    # Selected chord detail
    if sel_idx is not None and 0 <= sel_idx < 7:
        c = t_chords[sel_idx]
        st.markdown(
            f'<div style="margin:0.5rem 0;font-size:0.85rem;color:#94a3b8;">'
            f'<span style="color:#a78bfa;font-weight:700;">{c["name"]}</span>'
            f' · {c["quality"]} triad · Notes: '
            f'<span style="color:#60a5fa;">'
            f'{" · ".join(c["notes"])}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Genre progressions ─────────────────────────────────────────────────────
    st.markdown(
        f'#### 🔁 Genre Progressions'
        f'<span style="margin-left:0.6rem;font-size:0.72rem;font-weight:500;'
        f'background:#1e293b;color:#94a3b8;border:1px solid #334155;'
        f'border-radius:999px;padding:0.15rem 0.55rem;vertical-align:middle;">'
        f'Genre: {selected_genre}</span>',
        unsafe_allow_html=True,
    )

    _genre_progs = THEORY_PROGRESSIONS.get(selected_genre, THEORY_PROGRESSIONS["Rap"])
    _mode_progs  = _genre_progs.get(t_mode, [])

    # BPM for MIDI export — use analyzed track if available, else 120
    _export_bpm = 120.0
    if st.session_state.analysis:
        _export_bpm = float(st.session_state.analysis.get("bpm", 120.0) or 120.0)
    elif st.session_state.midi_analysis:
        _export_bpm = float((st.session_state.midi_analysis.get("midi_data") or {}).get("bpm", 120.0) or 120.0)
    _export_bpm = max(_export_bpm, 20.0)

    if not _mode_progs:
        st.info(f"No progressions defined for {selected_genre} in {t_mode} yet.")
    else:
        for prog in _mode_progs:
            _seq = [t_chords[d] for d in prog['degrees'] if d < len(t_chords)]
            _prog_tensions = [_CHORD_TENSION[t_mode][d] for d in prog['degrees'] if d < 7]
            _prog_tier = 'dissonant' if 'dissonant' in _prog_tensions else 'tension' if 'tension' in _prog_tensions else 'stable'
            _prog_tc = _TENSION_COLOR[_prog_tier]
            _pills = []
            for pi, pc in enumerate(_seq):
                _pills.append(
                    f'<div style="text-align:center;">'
                    f'<div style="background:#1e293b;border:1px solid #334155;'
                    f'border-radius:6px;padding:0.25rem 0.7rem;font-weight:700;'
                    f'color:#a78bfa;font-size:0.9rem;">{pc["name"]}</div>'
                    f'<div style="font-size:0.65rem;color:#64748b;margin-top:0.15rem;">'
                    f'{pc["numeral"]}</div></div>'
                )
                if pi < len(_seq) - 1:
                    _pills.append(
                        '<div style="color:#475569;font-size:1rem;'
                        'padding-top:0.3rem;">→</div>'
                    )
            _pills_html = (
                '<div style="display:flex;align-items:flex-start;gap:0.4rem;'
                'flex-wrap:wrap;margin-top:0.5rem;">'
                + ''.join(_pills) + '</div>'
            )
            st.markdown(
                f'<div class="move-card">'
                f'<div class="move-title">{prog["name"].upper()} — {prog["feel"]}'
                f'<span style="margin-left:0.6rem;font-size:0.6rem;font-weight:700;'
                f'text-transform:uppercase;letter-spacing:0.06em;color:{_prog_tc};">'
                f'· {_TENSION_LABEL[_prog_tier]}</span></div>'
                f'{_pills_html}</div>',
                unsafe_allow_html=True,
            )
            _safe_name = prog['name'].lower().replace(' ', '_')
            st.download_button(
                label=f"⬇️ Export MIDI  ·  {int(_export_bpm)} BPM",
                data=_progression_to_midi_bytes(_seq, bpm=_export_bpm),
                file_name=f"{t_root}_{t_mode}_{_safe_name}.mid",
                mime="audio/midi",
                key=f"midi_dl_{_tsig}_{selected_genre}_{_safe_name}",
            )

    # ── Harmonic Lattice ──────────────────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("#### ⬡ Harmonic Lattice")
    st.caption(
        "Your key, notes and chords on a note grid: → is a fifth, ↗ a major third, "
        "↘ a minor third. Major chords are up-triangles, minor chords down-triangles."
    )

    # Lattice data from MIDI. Three states besides success: no MIDI, read failed, no pitched notes.
    _lat_weights, _lat_chords, _lat_tritones = None, [], []
    _lat_status = "none"
    _lat_error = ""
    _lat_bytes = (st.session_state.midi_analysis or {}).get("midi_bytes")
    if _lat_bytes:
        try:
            _lat_data = _lattice_from_midi(_lat_bytes)
        except Exception as e:
            _lat_status, _lat_error = "error", str(e) or type(e).__name__
        else:
            if _lat_data is None:
                _lat_status = "no_pitched"
            else:
                _lat_weights, _lat_chords, _lat_tritones = _lat_data
                _lat_status = "ok"
    _lat_has_midi = _lat_status == "ok"

    # Key confidence only applies when the key came from audio and was not overridden
    _lat_conf = None
    if (st.session_state.analysis and (t_root, t_mode) == (auto_root, auto_mode)
            and detected_from == st.session_state.analysis.get("filename", "audio")):
        _lat_conf = (st.session_state.analysis.get("metrics") or {}).get("key_confidence")

    _lc = st.columns(5)
    _show_key = _lc[0].toggle("Key", value=True, key="lat_key")
    _show_heat = _lc[1].toggle("Note heat", value=True, key="lat_heat", disabled=not _lat_has_midi)
    _show_chords = _lc[2].toggle("Chords", value=True, key="lat_chords", disabled=not _lat_has_midi)
    _show_path = _lc[3].toggle("Path", value=True, key="lat_path", disabled=not _lat_has_midi)
    _show_tension = _lc[4].toggle("Tritones", value=True, key="lat_tension", disabled=not _lat_has_midi)

    _lat_view = lattice.LatticeView(
        tonic=_NOTES.index(t_root), mode=t_mode, confidence=_lat_conf,
        weights=_lat_weights, chords=_lat_chords, tritones=_lat_tritones,
        show_key=_show_key, show_heat=_show_heat, show_chords=_show_chords,
        show_path=_show_path, show_tension=_show_tension,
    )
    st.markdown(
        # Narrow screens scroll the lattice sideways inside this box (labels stay >= 11 px)
        f'<div class="lattice-scroll" style="margin:0.25rem 0 0.5rem 0;overflow-x:auto;'
        f'-webkit-overflow-scrolling:touch;">{lattice.render_svg(_lat_view)}</div>',
        unsafe_allow_html=True,
    )

    if _lat_status == "error":
        st.warning(
            f"Couldn't read this MIDI file for the lattice ({_lat_error}). "
            "The key layer still works; the rest of the app is unaffected."
        )
    elif _lat_status == "no_pitched":
        st.caption("This MIDI has no pitched notes (drum tracks only), so only the key layer shows.")
    elif _lat_status == "none":
        st.caption("Upload a MIDI file in the MIDI tab to add note heat, chords, the progression path and tritones.")
    elif _lat_chords:
        _strip = lattice.progression_strip(_lat_chords, _NOTES.index(t_root))
        _strip_parts = []
        for _i, (_name, _steps) in enumerate(_strip):
            if _steps is not None:
                _col = {1: '#34d399', 2: '#fbbf24', 3: '#f87171'}[_steps]
                _strip_parts.append(
                    f'<span style="color:{_col};font-size:0.7rem;margin:0 0.35rem;" '
                    f'title="{_steps} note(s) change">→{_steps}</span>'
                )
            _strip_parts.append(
                f'<span style="color:#e2e8f0;font-weight:700;">'
                f'<span style="color:#fbbf24;font-size:0.7rem;">{_i + 1}</span> {_name}</span>'
            )
        st.markdown(
            f'<div style="font-size:0.9rem;margin:0.2rem 0 0.6rem 0;">{"".join(_strip_parts)}</div>',
            unsafe_allow_html=True,
        )
        _trunc = lattice.truncation_note(len(_lat_chords))
        if _trunc:
            st.caption(_trunc)
        st.caption(
            "Chords show the estimated underlying major/minor triad in each bar, not a full chord name: "
            "7ths and added notes are reduced to a triad, ties go to the bass note, and inversions "
            "can be misread. "
            "Numbers between chords = notes that change between chords (1 = two notes shared). "
            "Tritones are drawn only when both notes sound in the same bar."
        )
    else:
        st.caption("No underlying major or minor triads found bar by bar in this MIDI. Notes still show as heat.")

    st.markdown(
        '<div class="footer-note">Theory tab updates automatically '
        'when a track is analyzed.</div>',
        unsafe_allow_html=True,
    )


# ── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-note">
    The Architect · Powered by librosa + Groq · Three-Move Rule · Executive Producer Audit
</div>
""", unsafe_allow_html=True)

