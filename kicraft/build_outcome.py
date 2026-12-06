"""Deterministic build outcomes shared by the CLI and its consumers."""

# Zero retains its fabrication-ready meaning; this is a usable, unapproved draft.
REVIEW_REQUIRED_RC = 9
STACKUP_OUTER_COPPER_CONFLICT = "outer_copper_stackup_requires_two_layers"
USB_REVIEW_WARNING = (
    "USB trace geometry was calculated from the nominal board stack-up; "
    "manufacturer confirmation is missing. Draft only, not fabrication approved."
)


def review_archive_notice(*, bench_power: bool) -> bytes:
    """Exact notice shared by the draft producer and authenticated downloader."""
    notice = USB_REVIEW_WARNING
    if bench_power:
        notice += "\nRestricted bench-supply design target; no transient or thermal bench qualification."
    return (notice + "\n").encode("utf-8")
