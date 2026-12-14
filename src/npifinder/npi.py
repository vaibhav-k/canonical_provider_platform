"""
NPI format validation.

Used to decide which source records can be trusted as a reference: only records whose
NPI passes ``is_valid_npi`` are used by the pool matcher and as training positives.
"""

from __future__ import annotations

NPI_PREFIX = (
    "80840"  # health-industry prefix included in the NPI check-digit calculation
)


def is_valid_npi(value: object) -> bool:
    """
    Return True if ``value`` is a well-formed NPI.

    A well-formed NPI has exactly 10 digits, starts with 1 or 2, and ends in a check
    digit. The check digit is the Luhn digit of the first nine digits with the
    health-industry prefix ``80840`` placed in front, which is how the NPI standard
    defines it.

    This checks format and check digit only. It does not check that the NPI exists or
    is active in NPPES, so a valid-looking NPI can still belong to the wrong provider.

    Args:
        value: Anything; it is converted to text and stripped first, so ``None`` and
            numbers are safe to pass.

    Returns:
        True when the format and check digit are correct, False otherwise.

    Example:
        >>> is_valid_npi("1234567893")
        True
        >>> is_valid_npi("1234567894")  # wrong check digit
        False
    """
    npi = str(value).strip()
    if len(npi) != 10 or not npi.isdigit() or npi[0] not in "12":
        return False
    total = 0
    for position, char in enumerate(reversed(NPI_PREFIX + npi[:-1])):
        digit = int(char)
        if position % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10) == npi[-1]
