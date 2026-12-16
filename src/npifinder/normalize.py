"""
Normalisation of names, addresses and phone numbers into comparable form.

Source systems write the same provider many ways ("Bob" and "Robert", "12 OAK ST." and
"12 Oak Street", "(214) 555-0101" and "214-555-0101"). Everything downstream compares
text for similarity, so each field is first reduced to one agreed form. ``prepare`` is
the entry point; the ``norm_*`` functions are its building blocks.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Final

import pandas as pd

# Common English nicknames mapped to a canonical first name.
NICKNAMES: Final[dict[str, str]] = {
    # Robert
    "bob": "robert",
    "rob": "robert",
    "bobby": "robert",
    "robbie": "robert",
    # William
    "bill": "william",
    "billy": "william",
    "will": "william",
    "willy": "william",
    "liam": "william",
    # James
    "jim": "james",
    "jimmy": "james",
    "jamie": "james",
    # Elizabeth
    "liz": "elizabeth",
    "lizzy": "elizabeth",
    "beth": "elizabeth",
    "betty": "elizabeth",
    "ellie": "elizabeth",
    "eliza": "elizabeth",
    # Katherine / Catherine
    "kate": "katherine",
    "katie": "katherine",
    "kathy": "katherine",
    "kat": "katherine",
    # Michael
    "mike": "michael",
    "mikey": "michael",
    # Richard
    "rick": "richard",
    "ricky": "richard",
    "dick": "richard",
    "rich": "richard",
    # Jennifer
    "jen": "jennifer",
    "jenny": "jennifer",
    "jenni": "jennifer",
    # Margaret
    "peggy": "margaret",
    "maggie": "margaret",
    "meg": "margaret",
    "marge": "margaret",
    # Thomas
    "tom": "thomas",
    "tommy": "thomas",
    # Christopher
    "chris": "christopher",
    "topher": "christopher",
    # Patricia
    "pat": "patricia",
    "patty": "patricia",
    "trish": "patricia",
    "trixie": "patricia",
    # Joseph
    "joe": "joseph",
    "joey": "joseph",
    # Daniel
    "dan": "daniel",
    "danny": "daniel",
    # Susan
    "sue": "susan",
    "susie": "susan",
    "suzy": "susan",
    # Anthony
    "tony": "anthony",
    # Deborah
    "deb": "deborah",
    "debbie": "deborah",
    # Steven / Stephen
    "steve": "steven",
    "stevie": "steven",
    # David
    "dave": "david",
    "davey": "david",
    # Emily
    "em": "emily",
    "emmy": "emily",
    "emma": "emily",
    # Andrew
    "andy": "andrew",
    "drew": "andrew",
    # Samuel
    "sam": "samuel",
    "sammy": "samuel",
    # Additional common names
    "alex": "alexander",
    "al": "alexander",
    "xander": "alexander",
    "ben": "benjamin",
    "benny": "benjamin",
    "charlie": "charles",
    "chuck": "charles",
    "ed": "edward",
    "eddie": "edward",
    "ted": "edward",
    "teddy": "edward",
    "greg": "gregory",
    "hank": "henry",
    "harry": "henry",
    "jack": "john",
    "johnny": "john",
    "jon": "jonathan",
    "jonny": "jonathan",
    "ken": "kenneth",
    "kenny": "kenneth",
    "matt": "matthew",
    "matty": "matthew",
    "max": "maxwell",
    "nate": "nathan",
    "nick": "nicholas",
    "nicky": "nicholas",
    "pete": "peter",
    "phil": "phillip",
    "ron": "ronald",
    "ronnie": "ronald",
    "tim": "timothy",
    "timmy": "timothy",
    "val": "valerie",
    "vic": "victor",
    "vicky": "victoria",
    "walt": "walter",
    "zack": "zachary",
    "zach": "zachary",
}
# Long street-type words mapped to the short form used after normalising.
STREET_ABBREVIATIONS: Final[dict[str, str]] = {
    # Core types
    "street": "st",
    "avenue": "ave",
    "boulevard": "blvd",
    "drive": "dr",
    "road": "rd",
    "parkway": "pkwy",
    # Common residential & urban types
    "lane": "ln",
    "court": "ct",
    "place": "pl",
    "terrace": "ter",
    "circle": "cir",
    "way": "way",
    "trail": "trl",
    "alley": "aly",
    "square": "sq",
    "plaza": "plz",
    "crescent": "cres",
    "close": "cl",
    "grove": "grv",
    "gardens": "gdns",
    "mews": "mews",
    "row": "row",
    "walk": "walk",
    # Highways & major thoroughfares
    "highway": "hwy",
    "freeway": "fwy",
    "expressway": "expy",
    "turnpike": "tpke",
    "route": "rte",
    "bypass": "byp",
    "causeway": "cswy",
    "loop": "loop",
    # Geographic & rural types
    "ridge": "rdg",
    "hill": "hl",
    "hills": "hls",
    "valley": "vly",
    "creek": "crk",
    "crossing": "xing",
    "point": "pt",
    "heights": "hts",
    "estates": "ests",
    "manor": "mnr",
    "village": "vlg",
    "view": "vw",
    "vista": "vis",
    "landing": "lndg",
    "bridge": "brg",
    "center": "ctr",
    "centre": "ctr",
    "station": "sta",
    "extension": "ext",
}

Row = dict[str, str]  # one normalised record, keyed by field name

DIRECTIONALS: Final[dict[str, str]] = {
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
}

GENERATIONAL_SUFFIXES: Final[dict[str, str]] = {
    "junior": "jr",
    "senior": "sr",
    "second": "ii",
    "2nd": "ii",
    "third": "iii",
    "3rd": "iii",
    "fourth": "iv",
    "4th": "iv",
}

_NOT_LETTER = re.compile(r"[^a-z]")
_NOT_ALNUM_SPACE = re.compile(r"[^a-z0-9 ]")
_NOT_DIGIT = re.compile(r"\D")
_LEADING_NUMBER = re.compile(r"^(\d+)")
# A trailing extension: "x123", "ext 12", "ext. 12", "Ext: 12", "extension 9", "#12".
_PHONE_EXT = re.compile(r"(?:ext(?:ension)?|x|#)[\s.:]*\d+\s*$", re.IGNORECASE)


def _ascii_fold(text: str) -> str:
    """Replace accented letters with their plain ASCII form ("José" -> "Jose")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii")


def _text(value: object) -> str:
    """Return ``value`` as text, with ``None``, NaN and ``pd.NA`` treated as empty."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def norm_name(value: object) -> str:
    """Lower-case a name, fold accents, keep letters only (drops spaces and dots)."""
    return _NOT_LETTER.sub("", _ascii_fold(_text(value)).lower())


def canonical_first(value: object) -> str:
    """
    Map known nicknames to a canonical first name.

    Names not in ``NICKNAMES`` are returned normalised but otherwise unchanged, e.g.
    ``"Bob"`` becomes ``"robert"`` and ``"Priya"`` becomes ``"priya"``.
    """
    name = norm_name(value)
    return NICKNAMES.get(name, name)


def norm_suffix(value: object) -> str:
    """
    Reduce a generational suffix to one short form.

    ``"Junior"`` and ``"Jr."`` both become ``"jr"``; ``"2nd"`` becomes ``"ii"``. The
    scorers treat two different suffixes as different people, so the same suffix
    written two ways must not look like two.
    """
    raw = _NOT_ALNUM_SPACE.sub("", _ascii_fold(_text(value)).lower()).strip()
    return GENERATIONAL_SUFFIXES.get(raw, norm_name(raw))


def norm_street(value: object) -> str:
    """
    Lower-case a street line; use standard abbreviations for types and directions.

    ``"12 Oak Street"`` and ``"12 OAK ST."`` both become ``"12 oak st"``;
    ``"100 North Oak Ave."`` becomes ``"100 n oak ave"``. The first word is never
    shortened as a street type, because with no house number it is the street's name
    (``"Parkway Plaza"``).
    """
    folded = _ascii_fold(_text(value)).lower().replace("'", "")
    out: list[str] = []
    for position, token in enumerate(_NOT_ALNUM_SPACE.sub(" ", folded).split()):
        if token in DIRECTIONALS:
            out.append(DIRECTIONALS[token])
        elif position > 0 and token in STREET_ABBREVIATIONS:
            out.append(STREET_ABBREVIATIONS[token])
        else:
            out.append(token)
    return " ".join(out)


def street_number(street: str) -> str:
    """
    Leading house number of a normalised street line, or an empty string.

    Used so that two addresses with different house numbers are never treated as the
    same place, however alike the street names are. ``"12a oak st"`` gives ``"12"``.
    """
    match = _LEADING_NUMBER.match(street)
    return match.group(1) if match else ""


def norm_phone(value: object) -> str:
    """
    Ten-digit North American phone number; empty if it cannot be read as one.

    A trailing extension ("x123", "ext. 12", "#12") and a leading country code ``1``
    are dropped. Anything else, such as a local ``555-0101`` or a foreign number, is
    treated as missing rather than guessed, so it is skipped instead of scored as a
    mismatch.
    """
    digits = _NOT_DIGIT.sub("", _PHONE_EXT.sub("", _text(value)))
    if len(digits) == 11 and digits.startswith("1"):
        return digits[1:]
    return digits if len(digits) == 10 else ""


def norm_zip(value: object) -> str:
    """First five digits of a ZIP code; empty if there are fewer than five."""
    digits = _NOT_DIGIT.sub("", _text(value))
    return digits[:5] if len(digits) >= 5 else ""


def _split_names(first: object, last: object) -> tuple[str, str]:
    """
    The first and last name as written, undoing the "Last, First" one-field form.

    Some systems keep the whole name in the last-name field and leave the first-name
    field blank. A comma there, with nothing in the first-name field, marks that form.
    A comma alongside a first name is left in the surname ("Patel, Jr").
    """
    first_text, last_text = _text(first), _text(last)
    if not first_text.strip() and "," in last_text:
        surname, _, given = last_text.partition(",")
        return given, surname
    return first_text, last_text


def prepare(df: pd.DataFrame, address_col: str = "address") -> list[Row]:
    """
    Turn a table of records into the normalised rows that the scorers compare.

    This is the single entry point to normalisation: the matchers, the scorers and the
    training-pair builders all work on its output, never on the raw table.

    Each returned row has these keys, all text:

    * ``record_id``, ``npi``: copied from the input (``npi`` stripped, not validated).
    * ``first_raw``: the first name as written, letters only (to spot an initial).
    * ``first``: the first name with nicknames mapped to the canonical name.
    * ``last``: letters only, lower case. ``suffix``: short form (``jr``, ``ii``).
    * ``middle``: the first letter of the middle name.
    * ``street``, ``number``: the normalised street line and its house number.
    * ``zip``, ``phone``: five-digit ZIP and ten-digit phone, or empty.
    * ``specialty``: lower case. ``state``: upper case.

    Args:
        df: Records with any of the columns ``record_id``, ``npi``, ``first_name``,
            ``middle_name``, ``last_name``, ``suffix``, ``zip``, ``phone``,
            ``specialty``, ``state`` and the address column. Missing columns and
            missing values are treated as empty, never as an error.
        address_col: Name of the street-address column. Source records use
            ``address``; a registry that calls it ``practice_address`` must be renamed
            first (see ``matchers.registry_reference``).

    Returns:
        One row per input row, in the same order.
    """
    rows: list[Row] = []
    columns = [str(c) for c in df.columns]
    records: list[list[Any]] = df.to_numpy(dtype=object).tolist()
    for values in records:
        row = dict(zip(columns, values, strict=True))
        street = norm_street(row.get(address_col))
        first_name, last_name = _split_names(
            row.get("first_name"), row.get("last_name")
        )
        rows.append(
            {
                "record_id": _text(row.get("record_id")),
                "npi": _text(row.get("npi")).strip(),
                "first_raw": norm_name(first_name),
                "first": canonical_first(first_name),
                "last": norm_name(last_name),
                "suffix": norm_suffix(row.get("suffix")),
                "middle": norm_name(row.get("middle_name"))[:1],
                "street": street,
                "number": street_number(street),
                "zip": norm_zip(row.get("zip")),
                "phone": norm_phone(row.get("phone")),
                "specialty": _text(row.get("specialty")).strip().lower(),
                "state": _text(row.get("state")).strip().upper(),
            }
        )
    return rows
