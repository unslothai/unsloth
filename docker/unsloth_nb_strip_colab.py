#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

# Remove the Colab-only "To run this, press Runtime > Run all ..." sentence, which is
# wrong inside Docker, keeping the rest of the header cell. Three modes:
#
#   unsloth_nb_strip_colab.py <a.ipynb> ...              strip in place (idempotent)
#   unsloth_nb_strip_colab.py --state <STATE> --dest <DEST>
#       strip + rehash each notebook whose hash still matches STATE
#   unsloth_nb_strip_colab.py --state <STATE> --dest <DEST> --populate <TEMPLATE> [--keep-intro]
#       first start: write the missing template files, already stripped, and record them
#
# Safe with refresh: content_sig classifies the intro cell as boilerplate, so the
# body digest is unchanged. Exit code is 0, or 1 when --populate left something undone.
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys

_INTRO_PREFIX = "to run this, press"

# Baked tqdm widgets render stuck on "Loading widget...".
_WIDGET_VIEW_MIME = "application/vnd.jupyter.widget-view+json"


def _is_intro_line(line):
    stripped = line.strip()
    low = stripped.lower()
    if low.startswith(_INTRO_PREFIX):
        return True
    if low.startswith("<!--") and stripped.endswith("-->"):
        return stripped[4:-3].strip().lower().startswith(_INTRO_PREFIX)
    return False


def _stage_metadata(staged, dest):
    """Copy dest's mode and owner to the staged file, or os.replace can leave it root-owned. Best effort."""
    try:
        st = os.stat(dest)
    except OSError:
        return
    try:
        os.chmod(staged, stat.S_IMODE(st.st_mode))
    except OSError:
        pass
    try:
        os.chown(staged, st.st_uid, st.st_gid)
    except (OSError, AttributeError):
        pass


def _strip_lines(lines):
    for i, line in enumerate(lines):
        if _is_intro_line(line):
            out = lines[:i] + lines[i + 1 :]
            if i < len(out) and out[i].strip() == "":
                out = out[:i] + out[i + 1 :]
            return out
    return None


def _strip_cell(cell):
    src = cell.get("source")
    if isinstance(src, str):
        lines = src.splitlines(keepends = True)
        as_str = True
    elif isinstance(src, list):
        lines = list(src)
        as_str = False
    else:
        return False
    new_lines = _strip_lines(lines)
    if new_lines is None:
        return False
    cell["source"] = "".join(new_lines) if as_str else new_lines
    return True


def _strip_intro(nb):
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return False
    changed = False
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "markdown":
            break
        if _strip_cell(cell):
            changed = True
    return changed


def _clean_widgets(nb):
    changed = False
    cells = nb.get("cells")
    if isinstance(cells, list):
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            outs = cell.get("outputs")
            if not isinstance(outs, list):
                continue
            kept = [
                o
                for o in outs
                if not (isinstance(o, dict) and _WIDGET_VIEW_MIME in (o.get("data") or {}))
            ]
            if len(kept) != len(outs):
                cell["outputs"] = kept
                changed = True
    md = nb.get("metadata")
    if isinstance(md, dict) and "widgets" in md:
        del md["widgets"]
        changed = True
    return changed


def _unlink(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _cleaned(raw):
    try:
        nb = json.loads(raw.decode("utf-8"))
        changed = _strip_intro(nb)
        if not (_clean_widgets(nb) or changed):
            return None
        return (json.dumps(nb, indent = 1, ensure_ascii = False) + "\n").encode("utf-8")
    except Exception:
        return None


def _stage_clean(path):
    raw = _read(path)
    new = _cleaned(raw)
    if new is None:
        return None
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(new)
    except OSError:
        _unlink(tmp)
        raise
    return tmp, hashlib.sha256(raw).hexdigest(), hashlib.sha256(new).hexdigest()


def _publish(tmp, path, before):
    try:
        # JupyterLab is serving the tree, so recheck before replacing.
        if _sha256(path) != before:
            _unlink(tmp)
            return False
        _stage_metadata(tmp, path)
        os.replace(tmp, path)
    except Exception:
        _unlink(tmp)
        return False
    return True


def _write_state(state_path, lines):
    tmp = state_path + ".tmp"
    try:
        with open(tmp, "w", encoding = "utf-8", errors = "surrogateescape") as f:
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, state_path)
    except OSError:
        _unlink(tmp)
        return False
    return True


def _resume(path, rec):
    """Finishes an interrupted publish, which would otherwise read as a user edit."""
    st = _stage_clean(path)
    if st is None:
        return False
    tmp, before, after = st
    if after != rec:
        _unlink(tmp)
        return False
    if not _publish(tmp, path, before):
        raise OSError("the interrupted publish is still open")
    return True


def strip_notebook(path, staged = None):
    try:
        st = _stage_clean(path)
    except OSError:
        return False
    if st is None:
        return False
    tmp, before, after = st
    if not _publish(tmp, path, before):
        return False
    if staged is not None:
        staged["sha256"] = after
    return True


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _sha256(path):
    return hashlib.sha256(_read(path)).hexdigest()


def _clean_marker(state_path):
    """The key covers the state and these rules, so a change to either rechecks."""
    key = hashlib.sha256(_read(state_path) + b"\0" + _read(__file__)).hexdigest()
    return os.path.join(os.path.dirname(state_path), ".unsloth_sync_clean"), key.encode()


def _mark_clean(state_path):
    try:
        path, key = _clean_marker(state_path)
        with open(path, "wb") as f:
            f.write(key)
    except OSError:
        pass


def _is_marked_clean(state_path):
    try:
        path, key = _clean_marker(state_path)
        return _read(path) == key
    except OSError:
        return False


def _mkdirs(path):
    if os.path.isdir(path):
        return
    parent = os.path.dirname(path)
    _mkdirs(parent)
    os.mkdir(path)
    _own_like(path, parent)


def _own_like(path, ref):
    try:
        st = os.stat(ref)
        os.chown(path, st.st_uid, st.st_gid)
    except (OSError, AttributeError):
        pass


def _create(path, data, mode, times):
    """Rename into place: a half-written file would pass for the user's own."""
    folder, name = os.path.split(path)
    _mkdirs(folder)
    tmp = os.path.join(folder, ".unsloth_nb_new." + name)
    _unlink(tmp)
    try:
        with open(tmp, "xb") as f:
            f.write(data)
        try:
            os.chmod(tmp, mode)
            if times:
                os.utime(tmp, ns = times)
        except OSError:
            pass
        _own_like(tmp, folder)
        if os.path.lexists(path):
            raise FileExistsError(path)
        os.rename(tmp, path)
    except OSError:
        _unlink(tmp)
        raise


def populate(
    template,
    state_path,
    dest,
    keep_intro = False,
):
    """A stop midway leaves no state; the next start adopts files by their bytes."""
    try:
        _unlink(state_path + ".tmp")
        open(state_path + ".tmp", "w").close()
    except OSError:
        print(
            f"[unsloth-nb] the sync state could not be staged in {dest}; "
            "leaving the sync marker off so the next start retries"
        )
        return 1

    umask = os.umask(0)
    os.umask(umask)
    records = {}
    cleaned = failed = 0
    all_clean = not keep_intro
    for root, _, files in os.walk(template):
        for name in files:
            src = os.path.join(root, name)
            rel = os.path.relpath(src, template)
            path = os.path.join(dest, rel)
            if rel == ".unsloth_template_commit" or os.path.islink(src):
                continue
            try:
                data = _read(src)
                st = os.stat(src)
                times = (st.st_atime_ns, st.st_mtime_ns)
                exists = os.path.exists(path)
                new = None
                if rel.endswith(".ipynb") and not (keep_intro and not exists):
                    new = _cleaned(data)
                if exists:
                    try:
                        have = _read(path)
                    except OSError:
                        have = None
                    if have is None or have not in (data, new):
                        # Do not record user files, or the refresh reads them as pristine.
                        print(f"[unsloth-nb] kept existing user file: {path}")
                        continue
                    if new is not None and have == data:
                        all_clean = False
                    data = have
                else:
                    if new is not None:
                        data, times = new, None
                    _create(path, data, 0o666 & ~umask, times)
                    cleaned += new is not None
                records[rel] = hashlib.sha256(data).hexdigest()
            except OSError:
                failed += 1

    lines = ["%s  %s" % (digest, rel) for rel, digest in records.items()]
    if os.path.isfile(state_path):
        # A retry keeps the refresh's records, else notebooks read as user edits.
        all_clean = False
        try:
            old = _read(state_path).decode("utf-8", "surrogateescape").split("\n")
        except OSError:
            print(
                f"[unsloth-nb] the sync state in {dest} is unreadable; leaving it alone "
                "rather than republishing it without the records it holds"
            )
            _unlink(state_path + ".tmp")
            return 1
        for line in old:
            rel = line.partition("  ")[2]
            if rel and rel not in records:
                lines.append(line)
    if not failed:
        # Stamp before state: a stop between them must not lose the stamp.
        try:
            shutil.copy2(
                os.path.join(template, ".unsloth_template_commit"),
                os.path.join(dest, ".unsloth_sync_commit"),
            )
        except OSError:
            pass
    if not _write_state(state_path, lines):
        failed += 1
    if failed:
        print(
            f"[unsloth-nb] {failed} notebook(s) could not be written; "
            "leaving the sync marker off so the next start retries"
        )
    else:
        print(f"[unsloth-nb] notebooks ready at {dest}")
        if all_clean:
            _mark_clean(state_path)
    if cleaned:
        print(f"[unsloth-nb] cleaned {cleaned} notebook(s) (Colab intro + widget outputs)")
    return int(failed > 0)


def migrate(state_path, dest):
    """Records each hash before publishing, so one lost state write cannot strand the set."""
    if _is_marked_clean(state_path):
        return 0
    try:
        with open(state_path, "r", encoding = "utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return 0

    out = list(lines)
    changed = 0
    stopped = False
    settled = True  # False once a read or write failed, so the next start looks again
    for i, line in enumerate(lines):
        parts = line.split("  ", 1)  # `<sha256> <relpath>`, separated by two spaces
        if len(parts) != 2:
            continue
        rec, rel = parts
        path = os.path.join(dest, rel)
        if not (rel.endswith(".ipynb") and os.path.isfile(path)):
            continue
        try:
            if _sha256(path) != rec:
                if _resume(path, rec):
                    changed += 1
                continue
            staged = _stage_clean(path)
        except OSError:
            settled = False
            continue
        if staged is None:
            continue
        tmp, before, after = staged
        if before != rec:
            _unlink(tmp)
            continue
        out[i] = "%s  %s" % (after, rel)
        if not _write_state(state_path, out):
            _unlink(tmp)
            out[i] = line
            stopped = True
            break
        if _publish(tmp, path, before):
            changed += 1
        else:
            out[i] = line
            settled = False
            _write_state(state_path, out)

    if settled and not stopped:
        _mark_clean(state_path)
    if changed:
        print(f"[unsloth-nb] cleaned {changed} notebook(s) (Colab intro + widget outputs)")
    if stopped:
        print(
            "[unsloth-nb] could not record the cleaned notebooks; leaving the rest for "
            "the next start"
        )
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description = "Strip the Colab-only intro sentence.")
    ap.add_argument("--state", help = "sync state file (enables migration mode)")
    ap.add_argument("--dest", help = "notebooks dir (with --state)")
    ap.add_argument("--populate", metavar = "TEMPLATE", help = "first start (with --state)")
    ap.add_argument("--keep-intro", action = "store_true", help = "populate without stripping")
    ap.add_argument("paths", nargs = "*", help = "notebooks to strip in place")
    args = ap.parse_args(argv)

    if args.state:
        if not args.dest:
            ap.error("--state requires --dest")
        if args.populate:
            return populate(args.populate, args.state, args.dest, args.keep_intro)
        return migrate(args.state, args.dest)

    changed = sum(1 for p in args.paths if strip_notebook(p))
    if changed:
        print(f"[unsloth-nb] cleaned {changed} notebook(s) (Colab intro + widget outputs)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
