"""Static dependency scan: find local modules referenced by the release but absent."""
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIRS = ["code/eval", "code/metrics", "code/chain", "code/tools"]

local = set()
for d in DIRS:
    for p in (ROOT / d).glob("*.py"):
        local.add(p.stem)

try:
    STD = set(sys.stdlib_module_names)
except AttributeError:  # python < 3.10
    STD = {
        "abc", "argparse", "array", "ast", "base64", "binascii", "bisect", "builtins",
        "bz2", "calendar", "cmath", "codecs", "collections", "colorsys", "concurrent",
        "contextlib", "copy", "csv", "ctypes", "dataclasses", "datetime", "decimal",
        "difflib", "dis", "enum", "errno", "fcntl", "filecmp", "fileinput", "fnmatch",
        "fractions", "ftplib", "functools", "gc", "getpass", "gettext", "glob", "gzip",
        "hashlib", "heapq", "hmac", "html", "http", "imaplib", "importlib", "inspect",
        "io", "ipaddress", "itertools", "json", "keyword", "linecache", "locale",
        "logging", "lzma", "math", "mimetypes", "multiprocessing", "netrc", "numbers",
        "operator", "os", "pathlib", "pickle", "pkgutil", "platform", "plistlib",
        "pprint", "profile", "pstats", "pty", "queue", "quopri", "random", "re",
        "secrets", "select", "selectors", "shlex", "shutil", "signal", "smtplib",
        "socket", "socketserver", "sqlite3", "ssl", "stat", "statistics", "string",
        "struct", "subprocess", "sys", "sysconfig", "tarfile", "tempfile", "textwrap",
        "threading", "time", "timeit", "token", "tokenize", "traceback", "types",
        "typing", "unicodedata", "unittest", "urllib", "uuid", "warnings", "wave",
        "weakref", "xml", "zipfile", "zlib", "__future__",
    }
THIRD = {
    "torch", "numpy", "PIL", "scipy", "safetensors", "einops", "yaml", "transformers",
    "tokenizers", "tqdm", "cv2", "skimage", "pandas", "matplotlib", "requests",
    "huggingface_hub", "accelerate", "decord", "pyarrow", "sentencepiece", "wandb",
    "gradio", "xlsxwriter", "imageio", "ftfy", "regex", "release_paths",
}

missing = {}
for d in DIRS:
    for p in sorted((ROOT / d).glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for nm in names:
                if nm in STD or nm in THIRD or nm in local:
                    continue
                missing.setdefault(nm, set()).add(p.relative_to(ROOT).as_posix())

print(f"local modules: {len(local)}")
if not missing:
    print("  no missing local imports")
for nm, users in sorted(missing.items()):
    print(f"  MISSING {nm:34s} <- {', '.join(sorted(users))}")