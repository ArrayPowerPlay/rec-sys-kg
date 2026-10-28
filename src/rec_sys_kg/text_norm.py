"""Text normalisation rules for track / artist / tag names (spec: DECISION_LOG C1, D22, D29).

Purpose
-------
Pure, dependency-free functions that turn the messy names found in Last.fm
scrobbles into comparison keys, so the same song written two ways ends up with
the same ID. Used by stage 1 (tracks, artists) and stage 6 (tags).
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_EXT = re.compile(r"\.(mp3|wav|flac|ogg|m4a|wma|aac|mp4)$")

# Notes that do NOT change which recording it is (C1/D22). Matched inside (...) or [...].
_NOTE = (
    r"(?:(?:\d{4}\s+)?(?:digital\s+)?remaster(?:ed)?(?:\s+version)?(?:\s+\d{4})?"
    r"|explicit|album\s+version|mono|stereo|bonus\s+track|radio\s+edit|single\s+version"
    r"|(?:feat\.?|featuring|ft\.?)\s+[^)\]]*)"
)
_BRACKET_NOTE = re.compile(rf"\s*[(\[]\s*{_NOTE}\s*[)\]]")
# Same notes written after a dash: "song - remastered 2009", "song - radio edit".
_DASH_NOTE = re.compile(
    r"\s+-\s+(?:(?:\d{4}\s+)?(?:digital\s+)?remaster(?:ed)?(?:\s+version)?(?:\s+\d{4})?"
    r"|album\s+version|mono|stereo|radio\s+edit|single\s+version|explicit)\s*$"
)
# Unparenthesised "feat. X": cut up to the next bracket or the end (see ``_strip_feat`` for the guards).
_FEAT = re.compile(r"\s+(?:feat\.?|featuring|ft\.)\s+[^(\[]*")

_ARTIST_JUNK = {
    "", "[unknown]", "unknown", "unknown artist", "<unknown>", "[no artist]", "no artist",
    "various artists", "various", "va", "v.a.", "v/a",
}
_TRACK_JUNK = re.compile(r"^(untitled|track\s*\d+)$")
_URL = re.compile(r"https?://|www\.")
_AND = re.compile(r"\s*&\s*|\s+\+\s+")


def _base(text: str | None) -> str:
    """NFKC + casefold + collapse whitespace (the common step of C1)."""
    if not text:
        return ""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _strip_feat(s: str) -> str:
    """Remove an unparenthesised "feat. X" clause, but only when it is clearly a credit.

    Many titles look like "Artist feat. Guest - Real Song" or "Show: Featuring Serbia";
    cutting those would merge different songs into one. So the clause is left alone when
    it contains ``-``, ``/`` or ``:``, is longer than 8 words, or follows a ``:`` / ``-``.
    """
    m = _FEAT.search(s)
    if not m:
        return s
    head, clause = s[: m.start()].rstrip(), m.group(0).strip()
    if not head or head[-1] in ":-\u2013" or re.search(r"[-/:]", clause) or len(clause.split()) > 8:
        return s
    return f"{head} {s[m.end():]}"


def normalize_track(name: str | None) -> str:
    """Return the comparison key of a track title.

    Removes file extensions and non-identity notes (remaster, explicit, album /
    single version, mono/stereo, bonus track, radio edit, feat. X). Keeps notes
    that denote a different recording (live, remix, acoustic, demo, ...). If
    stripping would leave nothing, the cleaned-but-unstripped title is returned.
    """
    s = _EXT.sub("", _base(name))
    out = s
    for _ in range(3):  # notes can be stacked: "(feat. x) (remastered)"
        new = _BRACKET_NOTE.sub("", out)
        new = _DASH_NOTE.sub("", new)
        new = _strip_feat(new)
        new = _WS.sub(" ", new).strip()
        if new == out:
            break
        out = new
    return out or s


def normalize_artist(name: str | None) -> str:
    """Return the comparison key of an artist name.

    NFKC, casefold, accents removed, ``&`` / ``+`` -> ``and``, leading ``the `` dropped.
    """
    s = _base(name)
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = _WS.sub(" ", _AND.sub(" and ", s)).strip()
    return s[4:] if s.startswith("the ") and len(s) > 4 else s


def junk_reason(artist_norm: str, track_norm: str) -> str | None:
    """Return why a (artist, track) key pair must be dropped, or ``None`` if it is usable."""
    if artist_norm in _ARTIST_JUNK:
        return "unknown_artist"
    if not track_norm:
        return "empty_track"
    if _TRACK_JUNK.match(track_norm):
        return "placeholder_track"
    if _URL.search(track_norm) or _URL.search(artist_norm):
        return "url_in_name"
    return None


# ---------------------------------------------------------------------------- tags (D29)
_PERSONAL_TAG = re.compile(
    r"^(seen live|favou?rites?|favou?rite .*|my .*|i own.*|albums? i own|owned|"
    r"\d+(\.\d+)?\s*(/\s*\d+\s*)?stars?|(five|four|three|two|one) stars?|"
    r"love[d]?|loved tracks?|check out|checkout|to listen|spotify|under 2000 listeners)$"
)


def tag_key(tag: str | None) -> str:
    """Return the merge key of a tag: lower-case with spaces, hyphens, underscores, dots removed.

    Makes "hip hop", "hip-hop" and "hiphop" collide (D29).
    """
    return re.sub(r"[\s\-_.]+", "", _base(tag))


def is_personal_tag(tag: str | None) -> bool:
    """Return True for tags that describe the listener, not the music ("seen live", "my ...", "5 stars")."""
    s = _base(tag)
    return not s or bool(_PERSONAL_TAG.match(s))
