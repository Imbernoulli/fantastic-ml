"""Regenerate custom_template.py and every <arm>.edit.py from template_header.py + arms/*.py.

The scaffold (custom_template.py) = the fixed header docstring + the default rule (arms/gciql.py)
as the editable region; each baseline edit replaces the editable region with arms/<arm>.py.
Run after changing an arm:  python3 build_edits.py
"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = "ogbench/impls/value_rule.py"
DEFAULT = "gciql"


def main():
    header = open(os.path.join(HERE, "template_header.py")).read()
    h_lines = header.count("\n")
    arms = sorted(f[:-3] for f in os.listdir(os.path.join(HERE, "arms")) if f.endswith(".py"))
    default = open(os.path.join(HERE, "arms", DEFAULT + ".py")).read()
    template = header + default
    open(os.path.join(HERE, "custom_template.py"), "w").write(template)
    t_lines = template.count("\n")
    for arm in arms:
        body = open(os.path.join(HERE, "arms", arm + ".py")).read()
        doc = ast.get_docstring(ast.parse(body)) or arm
        src = ('"""Baseline ' + arm + ' (replaces the editable region of ' + FILE + ').\n\n'
               + doc.replace('"""', "'''") + '\n"""\n'
               f"_FILE = {FILE!r}\n\n_CONTENT = {body!r}\n\n"
               "OPS = [\n    {\n        \"op\": \"replace\",\n        \"file\": _FILE,\n"
               f"        \"start_line\": {h_lines + 1},\n        \"end_line\": {t_lines},\n"
               "        \"content\": _CONTENT,\n    },\n]\n")
        open(os.path.join(HERE, arm + ".edit.py"), "w").write(src)
    print(f"template {t_lines} lines (editable {h_lines + 1}-{t_lines}); edits: {', '.join(arms)}")


if __name__ == "__main__":
    main()
