"""myomeasure_lib.py — shared helpers for the MyoMeasure stage-in / compute / stage-out flow.

Refactored from the single-process mock (``myomeasure_run.py``) so there is exactly
ONE implementation of: checksumming, subtree-mirroring stage-in (with the group-label
fix), the convert/infer command builders, mask sweeping, and the atomic stage-out.
Both the Snakemake rules and the retained ``myomeasure_run.py`` CLI import this module.

Pure standard library on purpose (no pandas / torch / snakemake), so it imports cleanly
in the lightweight ``snakemake`` env. The pandas aggregation lives in ``aggregate.py``,
which runs inside the ``cellpose`` env via ``conda run``.

Correctness invariants this module is responsible for (verified against the upstream
scripts in the myotube repo):

  * derive_group() in run_inference.py reads the experimental arm from the two directory
    NAMES immediately above ``tiff/`` (well = parent, condition = grandparent). Stage-in
    therefore mirrors the relative subtree AND preserves the source-root basename, so a
    direct-child well like ``A1`` keeps the right grandparent name instead of a synthetic
    ``in`` dir. See staged_well_dir().
  * run_inference.py writes ``*_cp_masks.tif`` next to each source TIFF (img_path.parent),
    never to ``-o``. Sources therefore live in local scratch so masks never touch the
    share; they are swept into results only when keep_masks is requested.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

# Source image extensions we ever stage in.
IMAGE_EXTS = (".tif", ".tiff", ".vsi")

# Derived artifacts the upstream scripts / Cellpose write next to sources. Never stage
# these back in as if they were source images, and never publish them by accident.
SKIP_SUFFIXES = ("_cp_masks.tif", "_flows.tif", "_seg.npy",
                 "_overlay.png", "_measurement_overlay.png")


# --------------------------------------------------------------------------
# identity / provenance
# --------------------------------------------------------------------------
def _sha1_12(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def well_id(rel: str) -> str:
    """Stable, filesystem- and regex-safe id for a well's relative path.

    Used as the Snakemake wildcard so messy real paths (spaces, parens, slashes such as
    ``Well plate_005/CM CTL (5-13-26)``) never enter wildcard regexes. The real path is
    mirrored into scratch as a COMPUTED value, not a wildcard.
    """
    return "w" + _sha1_12(rel)


def source_slug(source: Path) -> str:
    """Namespace scratch per source so two sources sharing a basename don't collide."""
    source = Path(source)
    return f"{source.name}__{_sha1_12(str(source))}"


def git_sha(repo_dir: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir or "."), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def run_id_for(scripts_dir: Path) -> str:
    """Timestamp + short git sha of the pipeline -> traceable, unique results folder."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{git_sha(scripts_dir) or 'nogit'}"


# --------------------------------------------------------------------------
# checksums
# --------------------------------------------------------------------------
def sha256(path: Path, _buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# safety
# --------------------------------------------------------------------------
def assert_local_scratch(scratch: Path, source: Path) -> None:
    """Fail loudly if scratch sits on a mounted share.

    Local scratch is what keeps masks off the share (constraint 2) and gives the local
    GPU fast IO. We always reject ``/Volumes/...`` scratch, and additionally reject
    scratch that shares a filesystem with a network source (catching "scratch on the
    share"). When the source is itself local (e.g. smoke testing against a local copy)
    the same-filesystem check is skipped so testing still works.
    """
    scratch = Path(scratch)
    if str(scratch.resolve()).startswith("/Volumes/"):
        raise ValueError(
            f"scratch_dir must be on a local disk, not a mounted share: {scratch}")

    source = Path(source)
    if not str(source.resolve()).startswith("/Volumes/"):
        return  # local source -> nothing to protect against

    probe = scratch
    while not probe.exists():
        probe = probe.parent
    if probe.stat().st_dev == source.stat().st_dev:
        raise ValueError(
            f"scratch_dir ({scratch}) is on the same filesystem as the shared source "
            f"({source}); point scratch_dir at a local disk so masks/tiffs never touch "
            "the share")


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------
def _is_skipped(p: Path) -> bool:
    return any(p.name.endswith(s) for s in SKIP_SUFFIXES)


def vsi_companion(vsi: Path) -> Path:
    """The Olympus VSI sidecar dir that holds the real pixel data.

    A ``.vsi`` file is only a small index; the tiles live in a sibling directory named
    ``_<stem>_`` (e.g. ``Foo.vsi`` -> ``_Foo_/stack1/frame_t_0.ets``). Stage-in MUST copy
    this companion or bioformats reads no image data.
    """
    vsi = Path(vsi)
    return vsi.parent / f"_{vsi.stem}_"


def _copy_tree_verified(src_dir: Path, dst_dir: Path, verify: bool) -> list[Path]:
    copied = []
    for src in sorted(Path(src_dir).rglob("*")):
        if src.is_dir():
            continue
        dst = Path(dst_dir) / src.relative_to(src_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if verify and sha256(src) != sha256(dst):
            raise IOError(f"checksum mismatch on stage-in: {src}")
        copied.append(dst)
    return copied


def discover_wells(source: Path) -> list[dict]:
    """Find wells under ``source`` (read-only). A *well* is the directory that holds
    (or, after conversion, will hold) a ``tiff/`` subdir feeding run_inference.

      * kind="vsi"       : a dir containing >=1 ``.vsi`` (convert .vsi -> tiff/)
      * kind="tiff_only" : a dir whose ``tiff/`` subdir has TIFFs but the well has NO
                           ``.vsi`` (already converted on the share; nothing to convert)

    Returns ``[{"rel": <posix relpath under source>, "kind": ...}, ...]`` sorted by rel.
    Wells with a ``.vsi`` always win the ``vsi`` classification (we re-convert from
    source for reproducibility and ignore any stale ``tiff/`` already on the share).
    """
    source = Path(source)
    wells: dict[str, str] = {}

    # vsi wells: the parent dir of each .vsi
    for vsi in source.rglob("*.vsi"):
        if _is_skipped(vsi):
            continue
        wells[vsi.parent.relative_to(source).as_posix()] = "vsi"

    # tiff_only wells: a tiff/ dir of real TIFFs whose well has no .vsi
    for tdir in source.rglob("tiff"):
        if not tdir.is_dir():
            continue
        rel = tdir.parent.relative_to(source).as_posix()
        if rel in wells:
            continue
        has_tiff = any(
            p.is_file() and p.suffix.lower() in (".tif", ".tiff") and not _is_skipped(p)
            for p in tdir.iterdir()
        )
        if has_tiff:
            wells[rel] = "tiff_only"

    return [{"rel": rel, "kind": wells[rel]} for rel in sorted(wells)]


def load_or_discover_wells(source: Path, cache_path: Path,
                           rediscover: bool = False) -> list[dict]:
    """Discover wells, caching the result to ``cache_path`` (a TSV) so resume runs don't
    re-walk the share. Pass rediscover=True (``--config rediscover=true``) to refresh."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not rediscover:
        wells = []
        for line in cache_path.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            rel, kind = line.split("\t")
            wells.append({"rel": rel, "kind": kind})
        return wells

    wells = discover_wells(source)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f'{w["rel"]}\t{w["kind"]}' for w in wells)
    cache_path.write_text("# rel\tkind\n" + body + ("\n" if body else ""))
    return wells


# --------------------------------------------------------------------------
# staging (the group-label fix lives here)
# --------------------------------------------------------------------------
def staged_well_dir(scratch_src: Path, prefix: str, rel: str) -> Path:
    """Scratch mirror of a well, preserving the subtree AND the source-root basename.

    ``prefix`` is the source folder's basename. Including it means a direct-child well
    (rel="A1") is staged at ``<scratch>/in/<prefix>/A1`` so the dir ABOVE the well keeps
    the source-root NAME — which is exactly what derive_group() reads as the grandparent
    of ``tiff/``. For nested wells the relevant Condition/Well names are already inside
    ``rel``; the extra ``prefix`` level is harmless because derive_group() only ever
    inspects the two names directly above ``tiff/``.
    """
    base = Path(scratch_src) / "in" / prefix
    return base if rel == "." else base / rel


def staged_tiff_dir(scratch_src: Path, prefix: str, rel: str) -> Path:
    return staged_well_dir(scratch_src, prefix, rel) / "tiff"


def stage_well(source: Path, rel: str, kind: str, scratch_src: Path, prefix: str,
               verify: bool = True) -> list[Path]:
    """Copy ONE well's source images share -> scratch, mirroring the subtree.

    Copy only (never move/delete the share). ``vsi`` wells copy ``*.vsi`` into the staged
    well dir; ``tiff_only`` wells copy the existing ``tiff/*.tif`` straight into the
    staged ``tiff/`` subdir so derive_group() still resolves the same group. Each copy is
    sha256-verified when ``verify`` (network shares truncate silently). Returns the list
    of staged destination paths.
    """
    src_well = Path(source) if rel == "." else Path(source) / rel
    if kind == "vsi":
        files = sorted(p for p in src_well.glob("*.vsi") if not _is_skipped(p))
        dst_dir = staged_well_dir(scratch_src, prefix, rel)
    elif kind == "tiff_only":
        tdir = src_well / "tiff"
        files = sorted(p for p in tdir.iterdir()
                       if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                       and not _is_skipped(p))
        dst_dir = staged_tiff_dir(scratch_src, prefix, rel)
    else:
        raise ValueError(f"unknown well kind: {kind!r}")

    if not files:
        raise FileNotFoundError(f"no source images for well {rel!r} (kind={kind})")

    dst_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    for src in files:
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        if verify and sha256(src) != sha256(dst):
            raise IOError(f"checksum mismatch on stage-in: {rel}/{src.name}")
        staged.append(dst)
        # A .vsi is just an index; copy its sidecar tile dir too, or conversion reads
        # no pixels. (tiff_only wells have no companion.)
        if kind == "vsi":
            comp = vsi_companion(src)
            if comp.is_dir():
                staged += _copy_tree_verified(comp, dst_dir / comp.name, verify)
    return staged


# --------------------------------------------------------------------------
# compute command builders (always list-arg; no shell, so spaces/parens are safe)
# --------------------------------------------------------------------------
def conda_python(conda_env: str) -> list[str]:
    """Argv prefix that runs a python under an EXISTING conda env without modifying it."""
    return ["conda", "run", "--no-capture-output", "-n", conda_env, "python"]


def convert_cmd(conda_env: str, scripts_dir: Path, well_dir: Path) -> list[str]:
    """convert_vsi_to_tiff.py <well_dir>  ->  writes <well_dir>/tiff/*.tif."""
    return conda_python(conda_env) + [
        str(Path(scripts_dir) / "convert_vsi_to_tiff.py"), str(well_dir)]


def infer_cmd(conda_env: str, scripts_dir: Path, tiff_dirs: list[Path], out_dir: Path,
              model: str = "cpsam", pixel_size: float | None = None,
              keep_masks: bool = True, verbose: bool = False) -> list[str]:
    """run_inference.py <tiff_dir>... -o <out_dir>  (one model load amortized per call).

    When keep_masks is False we pass ``--no-save-masks``: the masks would only ever land
    in scratch anyway, so skipping them saves disk + time and makes the "no masks unless
    requested" guarantee airtight.
    """
    cmd = conda_python(conda_env) + [str(Path(scripts_dir) / "run_inference.py")]
    cmd += [str(d) for d in tiff_dirs]
    cmd += ["-o", str(out_dir), "--model", str(model)]
    if pixel_size is not None:
        cmd += ["--pixel-size", str(pixel_size)]
    if not keep_masks:
        cmd += ["--no-save-masks"]
    if verbose:
        cmd += ["--verbose"]
    return cmd


# --------------------------------------------------------------------------
# mask sweep (only when keep_masks)
# --------------------------------------------------------------------------
def collect_masks(scratch_src: Path, dest_masks_dir: Path) -> int:
    """Sweep ``*_cp_masks.tif`` that run_inference wrote next to staged sources into the
    results bundle, preserving their relative subtree (mask filenames repeat across wells,
    so flattening would collide). Returns the number of masks copied."""
    src_in = Path(scratch_src) / "in"
    if not src_in.exists():
        return 0
    n = 0
    for m in sorted(src_in.rglob("*_cp_masks.tif")):
        dst = Path(dest_masks_dir) / m.relative_to(src_in)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(m, dst)
        n += 1
    return n


# --------------------------------------------------------------------------
# stage-out (atomic-ish publish + idempotent)
# --------------------------------------------------------------------------
def stage_out(local_out: Path, dest: Path, manifest: dict, verify: bool = True) -> dict:
    """Publish a local results bundle to ``dest`` on the share.

    Writes into ``<dest>.partial`` with per-file sha256, drops ``manifest.json`` (incl.
    those checksums), os.replace()s the dir into place, then writes ``_COMPLETE`` LAST as
    the commit point. Idempotent: a no-op if ``dest/_COMPLETE`` already exists (never
    re-copies gigabytes). Consumers must treat a results dir WITHOUT ``_COMPLETE`` as
    in-progress/abandoned. Returns the manifest actually written (with checksums).
    """
    local_out = Path(local_out)
    dest = Path(dest)
    complete = dest / "_COMPLETE"
    if complete.exists():
        return manifest

    partial = dest.parent / (dest.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}
    for f in sorted(local_out.rglob("*")):
        if f.is_dir():
            continue
        rel = f.relative_to(local_out)
        target = partial / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        if verify:
            cs = sha256(f)
            if cs != sha256(target):
                raise IOError(f"checksum mismatch on stage-out: {rel.as_posix()}")
            checksums[rel.as_posix()] = cs

    manifest = {**manifest, "checksums": checksums}
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Commit: move partial -> dest (atomic rename on the same filesystem), then mark done.
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(partial, dest)
    complete.write_text(dt.datetime.now().isoformat())
    return manifest
