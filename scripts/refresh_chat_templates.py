# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fetch the chat template of every model in the mapper and rewrite the fixture of tests/test_chat_templates_keep_text.py.

Run it before a release: python scripts/refresh_chat_templates.py. It reads tokenizer files only, no weights. Then run
the test: a template that newly loses text fails there. Look at each one: repair it, or add it to the known losses with
    python scripts/refresh_chat_templates.py --known"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "chat_templates.json"
KNOWN = ROOT / "tests" / "fixtures" / "chat_templates_known_losses.json"
_QUANTIZED = re.compile(r"-(unsloth-)?bnb-4bit$|-(fp8|nvfp4|mxfp4|bnb-8bit|int4|fp4)(-.*)?$")


def _models():
    sys.path.insert(0, str(ROOT))
    import unsloth.models.mapper as mapper

    names = {
        name.lower()
        for table in vars(mapper).values()
        if isinstance(table, dict)
        for pair in table.items()
        for name in pair
        if isinstance(name, str) and name.lower().startswith("unsloth/")
    }
    models = {}
    for name in sorted(names):
        models.setdefault(_QUANTIZED.sub("", name), []).append(name)
    return models


def _template(names):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError

    for name in names:
        try:
            files = {f.rfilename for f in HfApi().model_info(name).siblings}
        except RepositoryNotFoundError:
            continue
        config = {}
        template = None
        for file in ("tokenizer_config.json", "chat_template.json", "chat_template.jinja"):
            if file in files:
                text = Path(hf_hub_download(name, file)).read_text(encoding = "utf-8")
                loaded = {"chat_template": text} if file.endswith("jinja") else json.loads(text)
                config = config or loaded
                template = loaded.get("chat_template") or template
        if isinstance(template, list):
            template = {entry["name"]: entry["template"] for entry in template}
        tokens = {}
        for token in ("bos_token", "eos_token"):
            value = config.get(token)
            tokens[token] = value.get("content") if isinstance(value, dict) else value
        return {"template": template, **tokens}
    return None


def _lines(template):
    if isinstance(template, dict):
        return {name: _lines(text) for name, text in template.items()}
    return template.splitlines(keepends = True)


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--known", action = "store_true", help = "only rewrite the known losses")
    known = parser.parse_args().known
    if not known:
        models = _models()
        with ThreadPoolExecutor(8) as pool:
            found = list(pool.map(lambda m: _template([m, *models[m]]), sorted(models)))
        entries = {}
        for model, entry in zip(sorted(models), found):
            if entry and entry["template"]:
                entries.setdefault(json.dumps(entry, sort_keys = True), []).append(model.split("/")[1])
        data = [{"models": names, **json.loads(entry)} for entry, names in entries.items()]
        FIXTURE.parent.mkdir(exist_ok = True)
        for entry in data:
            entry["template"] = _lines(entry["template"])
        text = json.dumps(data, indent = 1, ensure_ascii = False) + "\n"
        FIXTURE.write_text(text, encoding = "utf-8", newline = "\n")
        print(f"{len(data)} templates of {sum(len(e['models']) for e in data)} models, {len(text):,} characters")
    else:
        sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
        from test_chat_templates_keep_text import all_losses

        text = json.dumps(all_losses(), indent = 1, sort_keys = True) + "\n"
        KNOWN.write_text(text, encoding = "utf-8", newline = "\n")
        print(f"wrote {KNOWN.name}: read the diff before you commit it")


if __name__ == "__main__":
    main()
