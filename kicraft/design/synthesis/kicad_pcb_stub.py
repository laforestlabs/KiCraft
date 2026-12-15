"""Emit `<PROJECT>.kicad_pcb` populated with footprints + nets from the BOM.

When ``bom.connections`` is populated by the wiring stage, every part's
footprint is loaded from the KiCad 9 stock footprint libraries, every
``NetConnection`` is registered as a ``pcbnew.NETINFO_ITEM``, and each
pad is connected to its net via ``pad.SetNetCode(...)``. The PCB's
ratsnest is then non-empty, which is what ``solve-subcircuits`` and
``autoexperiment`` actually consume.

If ``bom.connections`` is empty (Stage A pre-wiring callers, or tests),
the function falls back to writing an empty board (the prior behavior).
This keeps existing callers working unchanged.

Uses the shared scoped native loader, with owned footprints and fresh
item UUIDs transferred to the destination board.
"""

from __future__ import annotations

from pathlib import Path

from ..models import BOM, MIN_BOARD_COPPER_LAYERS
from .footprint_library import load_footprint
from .parts_lookup import DEFAULT_KICAD_FOOTPRINT_DIR

#: The board a design that states no stack-up gets: two copper layers, the fab-standard board
#: every earlier stage assumes.
DEFAULT_COPPER_LAYERS = MIN_BOARD_COPPER_LAYERS


class PadBindingError(ValueError):
    """A wired endpoint's pin matches no pad on the part's footprint.

    Silently skipping the endpoint (the pre-KC-V8YWN8 behaviour) leaves the
    pad netless: netless pads produce no ratsnest, so the board routes and
    passes DRC with electrically dead copper. The §9.27 BOM-commit gate
    rejects incompatible symbol/footprint pairs upstream; this raise is the
    defense-in-depth for states that predate the gate.
    """


def _heavy_usb_shield(pcbnew, fp, part):
    """Grow only the copper lands on the 2 oz power-entry shield slots."""
    from ..recipes.usb_c_constant_current import CURRENT_GRANTED_USB_C

    if part.recipe_id != CURRENT_GRANTED_USB_C.recipe or part.recipe_role != "receptacle":
        return
    expected = next(p for p in CURRENT_GRANTED_USB_C.parts if p.role == "receptacle")
    if (part.mpn, part.footprint) != (expected.mpn, expected.footprint):
        raise PadBindingError("unreviewed heavy-copper USB receptacle")
    # Retain the manufacturer's drill lengths, slot centres and orientation.
    # 0.26 mm annulus clears the 0.254 mm component floor on both axes.
    slots = {"1": 1.7, "2": 1.2, "3": 1.2, "4": 1.7}
    for pad in fp.Pads():
        number = pad.GetNumber()
        if number not in slots:
            continue
        drill = pad.GetDrillSize()
        if (pad.GetAttribute() != pcbnew.PAD_ATTRIB_PTH
                or (drill.x, drill.y) != (pcbnew.FromMM(0.6), pcbnew.FromMM(slots.pop(number)))):
            raise PadBindingError(f"unexpected shield drill at {part.ref}.{number}")
        extra = pcbnew.FromMM(0.52)
        pad.SetSize(pcbnew.VECTOR2I(drill.x + extra, drill.y + extra))
    if slots:
        raise PadBindingError(f"missing shield slots on {part.ref}")


def _split_footprint_id(fid: str) -> tuple[str, str]:
    library, _, name = fid.partition(":")
    if not library or not name:
        raise ValueError(f"bad footprint id {fid!r} (expected 'Library:Name')")
    return library, name


def _normalize_text_heights(pcbnew_mod, fp) -> None:
    """Bump SILK-layer footprint text below the board's min_text_height up to it.

    Curated (easyeda2kicad-converted) footprints can carry sub-0.8 mm silk
    text, and every generated board's constraint is
    DEFAULT_RULES['min_text_height'] (0.8 mm) -- KiCad's silk text-height DRC
    then warns on every instance. Silk layers only: the constraint doesn't
    police Fab text, and silk_refdes deliberately parks unfittable refdes
    there. Same single-seam rationale as the courtyard repair above.
    """
    from .kicad_pro import DEFAULT_RULES

    silk = {pcbnew_mod.F_SilkS, pcbnew_mod.B_SilkS}
    min_h = pcbnew_mod.FromMM(DEFAULT_RULES["min_text_height"])
    min_t = pcbnew_mod.FromMM(DEFAULT_RULES["min_text_thickness"])
    texts = [fp.Reference(), fp.Value()]
    texts += [
        it for it in fp.GraphicalItems() if it.GetClass() in ("PCB_TEXT", "FP_TEXT", "PCB_FIELD")
    ]
    for t in texts:
        if t.GetLayer() not in silk:
            continue
        size = t.GetTextSize()
        h = min(size.x, size.y)
        if 0 < h < min_h:
            scale = min_h / h
            t.SetTextSize(
                pcbnew_mod.VECTOR2I(
                    max(int(size.x * scale), min_h), max(int(size.y * scale), min_h)
                )
            )
            t.SetTextThickness(max(int(t.GetTextThickness() * scale), min_t))


def _apply_copper_layers(pcbnew_mod, board, copper_layers: int) -> None:
    """Declare the board's copper stack-up (pcbnew's own default is two layers).

    ``SetCopperLayerCount`` both enables the inner layers and writes them into the file's
    ``(layers ...)`` block, which is what the placer, router, DRC and fab export read.
    """
    if int(copper_layers) != board.GetCopperLayerCount():
        board.SetCopperLayerCount(int(copper_layers))


def write_empty_pcb(
    project_dir: Path,
    project_stem: str,
    bom: BOM | None = None,
    *,
    project_root: Path | None = None,
    stock_dir: Path = DEFAULT_KICAD_FOOTPRINT_DIR,
    copper_layers: int = DEFAULT_COPPER_LAYERS,
    usb_stack_profile: str | None = None,
) -> Path:
    """Create `<project_stem>.kicad_pcb`.

    Empty board when ``bom`` is None or ``bom.connections`` is empty
    (Stage A backwards compatibility). Populated board with footprints
    and nets otherwise.

    ``copper_layers`` declares the board's stack-up. Every stage after this one (placement,
    routing, pour, DRC, fab export) follows the board file, so this is the single place the
    requested layer count is applied; the default is the conventional two-layer board.
    """
    import pcbnew  # noqa: WPS433 — local import keeps non-pcbnew callers (tests) clean

    out = project_dir / f"{project_stem}.kicad_pcb"

    def save_seed(board) -> None:
        from kicraft.pcb_layers import USB_FOUR_LAYER_PROFILE, stamp_usb_four_layer_stack
        from .rf_layout import corner_antennas

        rf_thickness = {spec["board_thickness_mm"] for _, _, spec in corner_antennas(bom)} if bom else set()
        if rf_thickness:
            if copper_layers != 2 or len(rf_thickness) != 1:
                raise ValueError("incompatible copper stack for the reviewed chip antenna corner")
            board.GetDesignSettings().SetBoardThickness(pcbnew.FromMM(rf_thickness.pop()))

        if usb_stack_profile is not None and (usb_stack_profile != USB_FOUR_LAYER_PROFILE or copper_layers != 4):
            raise ValueError("unsupported native USB review stack")
        from kicraft.autoplacer.hardware.keepout_extract import review_esp_antenna_keepout

        review_esp_antenna_keepout(board, extend=True, native_usb=bool(usb_stack_profile))
        board.Save(str(out))
        if usb_stack_profile:
            stamp_usb_four_layer_stack(out)

    if bom is None or not bom.connections:
        board = pcbnew.NewBoard(str(out))
        _apply_copper_layers(pcbnew, board, copper_layers)
        save_seed(board)
        return out

    board = pcbnew.NewBoard(str(out))
    _apply_copper_layers(pcbnew, board, copper_layers)

    # Scatter footprints on a 200×150 mm grid; the autoplacer.json
    # carries the real placement plan, this just gets parts on the board.
    fps_by_ref: dict[str, object] = {}
    cols = 10
    pitch_mm = 20.0
    origin_x_mm = 20.0
    origin_y_mm = 20.0

    for idx, part in enumerate(bom.parts):
        lib, name = _split_footprint_id(part.footprint)
        fp, _lib_dir = load_footprint(
            pcbnew, lib, name, project_root=project_root, stock_dir=stock_dir
        )
        _normalize_text_heights(pcbnew, fp)
        _heavy_usb_shield(pcbnew, fp, part)
        fp.SetReference(part.ref)
        fp.SetValue(part.value)
        if not part.assembly:
            attributes = fp.GetAttributes()
            attributes |= getattr(pcbnew, "FP_EXCLUDE_FROM_BOM", 0)
            attributes |= getattr(pcbnew, "FP_EXCLUDE_FROM_POS_FILES", 0)
            fp.SetAttributes(attributes)
        col = idx % cols
        row = idx // cols
        x_mm = origin_x_mm + col * pitch_mm
        y_mm = origin_y_mm + row * pitch_mm
        fp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(x_mm), pcbnew.FromMM(y_mm)))
        board.Add(fp)
        fps_by_ref[part.ref] = fp

    # Precompute pads grouped by (ref, number) once so the inner endpoint
    # loop is O(1) hashed lookup instead of O(P) linear scan. KiCad treats
    # every pad sharing a number as electrically one node (split thermal
    # pads, dual-terminal tactile switches), so all matching instances --
    # not just the first -- must carry the net or DRC flags the shared
    # copper. Empty-number pads (mounting holes / NPTH) are excluded so
    # unrelated standoffs never get bucketed together.
    pads_by_ref_num: dict[str, dict[str, list]] = {}
    for ref, fp in fps_by_ref.items():
        by_num: dict[str, list] = {}
        for pad in list(fp.Pads()):
            num = pad.GetNumber()
            if not num:
                continue
            by_num.setdefault(num, []).append(pad)
        pads_by_ref_num[ref] = by_num

    unbound: list[str] = []
    for conn in bom.connections:
        net = pcbnew.NETINFO_ITEM(board, conn.net_name)
        board.Add(net)
        net_code = net.GetNetCode()
        for ep in conn.endpoints:
            pads = pads_by_ref_num.get(ep.ref, {}).get(ep.pin, ())
            if not pads:
                # A no-op here ships dead copper (see PadBindingError);
                # collect every miss so one error names the whole problem.
                have = sorted(pads_by_ref_num.get(ep.ref, {}))
                unbound.append(
                    f"{ep.ref}.{ep.pin} (net {conn.net_name!r}; "
                    f"footprint pads: {', '.join(have) or 'none'})"
                )
                continue
            for pad in pads:
                pad.SetNetCode(net_code)
    if unbound:
        raise PadBindingError(
            "wired endpoint(s) match no footprint pad and would become "
            "invisible dead copper: "
            + "; ".join(unbound[:20])
            + (f" (+{len(unbound) - 20} more)" if len(unbound) > 20 else "")
        )

    _draw_board_outline(pcbnew, board, fps_by_ref.values())

    save_seed(board)
    return out


def _draw_board_outline(pcbnew_mod, board, footprints, *, margin_mm: float = 5.0) -> None:
    """Draw an Edge.Cuts rectangle enclosing every placed footprint + margin.

    Downstream tools (``compose-subcircuits``, KiCad Routing Tools) require a non-zero
    board outline: without one the seed board's edge bbox is ``0×0`` and the
    parent composer under-sizes the board, leaving footprints outside the
    edges so the router produces no routed session. This is a *seed* outline — compose
    re-sizes the parent properly; the stub only needs a valid enclosure so the
    geometry is well-formed at every stage.
    """
    bbox = None
    for fp in footprints:
        try:
            fbb = fp.GetBoundingBox()
        except TypeError:
            # Older pcbnew signatures require explicit include-text flags.
            fbb = fp.GetBoundingBox(True, False)
        if bbox is None:
            bbox = fbb
        else:
            bbox.Merge(fbb)

    if bbox is None:
        return

    margin = pcbnew_mod.FromMM(margin_mm)
    left = bbox.GetLeft() - margin
    top = bbox.GetTop() - margin
    right = bbox.GetRight() + margin
    bottom = bbox.GetBottom() + margin

    rect = pcbnew_mod.PCB_SHAPE(board)
    rect.SetShape(pcbnew_mod.SHAPE_T_RECT)
    rect.SetStart(pcbnew_mod.VECTOR2I(left, top))
    rect.SetEnd(pcbnew_mod.VECTOR2I(right, bottom))
    rect.SetLayer(pcbnew_mod.Edge_Cuts)
    rect.SetWidth(pcbnew_mod.FromMM(0.1))
    board.Add(rect)
