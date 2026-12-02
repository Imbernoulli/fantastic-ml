"""Submission lint for lobgen/generator.py (fixed). Floor defence on every venue.

Rejects:
  * a file larger than 256 KB, or larger than 32 KB after zlib level-9 compression (the compressed
    size bounds how much information the source can carry, whatever encoding hides it);
  * data blobs: any string/bytes literal longer than 4,096 characters, or long base64/hex-like
    runs (>= 2,048 chars) anywhere in the source, or numeric list/tuple literals with more than
    2,048 elements (market data must not be smuggled into the generator);
  * network and process-escape modules and calls: socket, ssl, urllib, http, requests, httpx,
    aiohttp, ftplib, smtplib, telnetlib, websocket(s), paramiko, pycurl, subprocess, pty, ctypes,
    and os.system / os.popen / os.exec* / os.spawn* / os.fork* (multi-process training goes through
    `multiprocessing` / `torch.multiprocessing` / `torch.distributed`, which stay allowed);
  * dynamic code execution that defeats the lint: eval/exec/compile/__import__/importlib.

  python -m lobkit.lint path/to/generator.py   -> exit 0 if clean, 1 with reasons otherwise
"""
from __future__ import annotations

import ast
import re
import sys
import zlib

MAX_BYTES = 256 * 1024
MAX_ZLIB = 32 * 1024  # zlib level 9, on the UTF-8 source
MAX_LITERAL = 4096
MAX_RUN = 2048
MAX_SEQ = 2048
BANNED_MODULES = {"socket", "ssl", "urllib", "urllib2", "urllib3", "http", "requests", "httpx", "aiohttp",
                  "ftplib", "smtplib", "telnetlib", "websocket", "websockets", "paramiko", "pycurl",
                  "subprocess", "pty", "ctypes", "importlib", "asyncio.subprocess"}
BANNED_OS = re.compile(r"^(system|popen|exec\w*|spawn\w*|fork\w*|posix_spawn\w*)$")
BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
RUN = re.compile(r"[A-Za-z0-9+/=_\-]{%d,}" % MAX_RUN)


def lint_source(src: str):
    errs = []
    if len(src.encode()) > MAX_BYTES:
        errs.append(f"file is {len(src.encode())} bytes > {MAX_BYTES}")
    zlen = len(zlib.compress(src.encode(), 9))
    if zlen > MAX_ZLIB:
        errs.append(f"file is {zlen} bytes after zlib level-9 compression > {MAX_ZLIB}")
    if RUN.search(src):
        errs.append(f"base64/hex-like run of >= {MAX_RUN} characters (data blob)")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return errs + [f"syntax error: {e}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and len(node.value) > MAX_LITERAL:
            errs.append(f"line {node.lineno}: literal of {len(node.value)} chars (data blob)")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) > MAX_SEQ:
            errs.append(f"line {node.lineno}: sequence literal with {len(node.elts)} elements (data blob)")
        if isinstance(node, ast.Dict) and len(node.keys) > MAX_SEQ:
            errs.append(f"line {node.lineno}: dict literal with {len(node.keys)} entries (data blob)")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_MODULES or a.name in BANNED_MODULES:
                    errs.append(f"line {node.lineno}: import {a.name}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in BANNED_MODULES or node.module in BANNED_MODULES:
                errs.append(f"line {node.lineno}: from {node.module} import ...")
            if root == "os" and any(BANNED_OS.match(a.name) for a in node.names):
                errs.append(f"line {node.lineno}: from os import {[a.name for a in node.names]}")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os" \
                and BANNED_OS.match(node.attr):
            errs.append(f"line {node.lineno}: os.{node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            errs.append(f"line {node.lineno}: {node.func.id}()")
        if isinstance(node, ast.Name) and node.id in ("__builtins__", "builtins"):
            errs.append(f"line {node.lineno}: access to {node.id}")
    return errs


def main(argv=None):
    argv = argv or sys.argv[1:]
    bad = 0
    for p in argv:
        errs = lint_source(open(p, encoding="utf-8", errors="replace").read())
        if errs:
            bad = 1
            print(f"LINT FAIL {p}")
            for e in errs:
                print("  " + e)
        else:
            print(f"LINT OK {p}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
