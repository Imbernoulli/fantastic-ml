"""Regenerate arms/*.py, custom_template.py and every <arm>.edit.py.

  arm_src/flat_family.py   -> rlpd, rnd, explore      (one-step SAC learner, knobs differ)
  arm_src/supe_family.py   -> supe, traj_skills, supe_hilp, hilp_skills
  arm_src/supe_emp.py      -> supe_emp
  arm_src/dsrl.py          -> dsrl
The scaffold (custom_template.py) = template_header.py + the default method (arms/rlpd.py) as the
editable region; each baseline edit replaces the editable region with arms/<arm>.py.
Run after changing an arm:  python3 build_edits.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = "supe/r2_method.py"
DEFAULT = "rlpd"

FLAT = {
    "rlpd": dict(
        title="RLPD -- Ball, Smith, Kostrikov & Levine, \"Efficient Online Reinforcement Learning with Offline Data\" "
              "(ICML 2023), arXiv:2302.02948, with reward-free prior data: every batch is half prior data, the prior "
              "transitions labelled with the dataset's minimum reward: ExPLORe's 'MinR' comparison (arXiv:2311.05067, "
              "Sec. 5.2, the UDS min-reward labelling of Yu et al. 2022 with RLPD). No exploration bonus.",
        offline="0.5", rndoff="False", rndon="False"),
    "rnd": dict(
        title="Online RND -- Burda et al., \"Exploration by Random Network Distillation\" (ICLR 2019), "
              "arXiv:1810.12894, on the same SAC learner, ignoring the prior data: SUPE's 'Online' baseline "
              "(README: ExPLORe's command with --offline_ratio=0 --use_rnd_offline=False).",
        offline="0.0", rndoff="False", rndon="True"),
    "explore": dict(
        title="ExPLORe -- Li, Zhang, Kostrikov et al., \"Accelerating Exploration with Unlabeled Prior Data\" "
              "(NeurIPS 2023), arXiv:2311.05067: prior transitions relabelled with an optimistic reward (dataset "
              "minimum + RND bonus) and replayed with RLPD; the RND bonus also on the online data, as configured for "
              "the OGBench single-task suite by SUPE (arXiv:2410.18076).",
        offline="0.5", rndoff="True", rndon="True"),
}
SUPE = {
    "supe": dict(
        title="SUPE -- Wilcoxson, Li, Frans & Levine, \"Leveraging Skills from Unlabeled Prior Data for Efficient "
              "Online Exploration\" (ICML 2025), arXiv:2410.18076: trajectory skills (OPAL VAE) pretrained on the "
              "prior data, and the prior data labelled with skills and optimistic rewards replayed by the high-level "
              "agent.",
        script="train_finetuning_supe.py", skills="opal", offline="0.5", rndoff="True", extra="",
        skilldoc="OPAL VAE, H = 4, latent dim 8, KL coef 0.1 (0.2 on the manipulation setting), 1M steps.",
        random="the VAE's state-conditioned prior"),
    "traj_skills": dict(
        title="Online w/ Trajectory Skills -- SUPE's ablation (arXiv:2410.18076, Sec. 5.2): the same pretrained "
              "trajectory skills, the high-level agent trained from online data only.",
        script="train_finetuning_supe.py", skills="opal", offline="0.0", rndoff="False", extra="--offline_ratio=0",
        skilldoc="OPAL VAE, H = 4, latent dim 8, KL coef 0.1 (0.2 on the manipulation setting), 1M steps.",
        random="the VAE's state-conditioned prior"),
    "supe_hilp": dict(
        title="SUPE (HILP) -- SUPE with HILP skills (Park, Kreiman & Levine, \"Foundation Policies with Hilbert "
              "Representations\", ICML 2024, arXiv:2402.15567) instead of trajectory skills; prior data labelled "
              "with the normalised latent displacement and replayed (arXiv:2410.18076, Sec. 5.2).",
        script="train_finetuning_supe_hilp.py", skills="hilp", offline="0.5", rndoff="True", extra="",
        skilldoc="HILP representation + skill policy, skill dim 32, 1M steps (r2lib/hilp.py).",
        random="uniform latents"),
    "hilp_skills": dict(
        title="Online w/ HILP Skills -- SUPE's ablation (arXiv:2410.18076, Sec. 5.2): pretrained HILP skills, the "
              "high-level agent trained from online data only.",
        script="train_finetuning_supe_hilp.py", skills="hilp", offline="0.0", rndoff="False", extra="--offline_ratio=0",
        skilldoc="HILP representation + skill policy, skill dim 32, 1M steps (r2lib/hilp.py).",
        random="uniform latents"),
}


def wrap(text, width=96):
    out, line = [], "#"
    for w in text.split():
        if len(line) + 1 + len(w) > width:
            out.append(line)
            line = "#"
        line += " " + w
    out.append(line)
    return "\n".join(out)


def comment_to_doc(src):
    """Leading comment block -> module docstring (arms are read as modules)."""
    lines = src.splitlines(keepends=True)
    i = 0
    doc = []
    while i < len(lines) and lines[i].startswith("#"):
        doc.append(lines[i][2:] if lines[i].startswith("# ") else lines[i][1:])
        i += 1
    body = "".join(lines[i:])
    return '"""' + "".join(doc).rstrip().replace('"""', "'''") + '\n"""\n' + body


def gen_arms():
    os.makedirs(os.path.join(HERE, "arms"), exist_ok=True)
    flat = open(os.path.join(HERE, "arm_src", "flat_family.py")).read()
    head_end = flat.index("# Port of ")
    for arm, k in FLAT.items():
        s = wrap(k["title"]) + "\n#\n" + flat[head_end:]
        s = s.replace("OFFLINE_RATIO = 0.5          #", f"OFFLINE_RATIO = {k['offline']}          #")
        s = s.replace("RND_OFFLINE = True           #", f"RND_OFFLINE = {k['rndoff']}           #")
        s = s.replace("RND_ONLINE = True            #", f"RND_ONLINE = {k['rndon']}            #")
        s = s.replace("# ---- method knobs (ExPLORe)", f"# ---- method knobs ({arm})")
        if arm != "explore":
            s = s.replace("#   --offline_relabel_type=min --use_rnd_offline=True --use_rnd_online=True --rnd_config.coeff=2",
                          f"#   --offline_relabel_type=min --use_rnd_offline={k['rndoff']} --use_rnd_online={k['rndon']} "
                          f"--rnd_config.coeff=2" + (" --offline_ratio=0" if k["offline"] == "0.0" else ""))
        open(os.path.join(HERE, "arms", arm + ".py"), "w").write(comment_to_doc(s))
    sf = open(os.path.join(HERE, "arm_src", "supe_family.py")).read()
    for arm, k in SUPE.items():
        s = sf.replace("# @@TITLE@@", wrap(k["title"]))
        for key, val in (("SCRIPT", k["script"]), ("SKILLS", k["skills"]), ("OFFRATIO", k["offline"]),
                         ("RNDOFF", k["rndoff"]), ("EXTRA", k["extra"]), ("SKILLDOC", k["skilldoc"]),
                         ("RANDOM", k["random"])):
            s = s.replace(f"@@{key}@@", val)
        assert "@@" not in s, arm
        open(os.path.join(HERE, "arms", arm + ".py"), "w").write(comment_to_doc(s))
    for arm in ("supe_emp", "dsrl"):
        s = open(os.path.join(HERE, "arm_src", arm + ".py")).read()
        open(os.path.join(HERE, "arms", arm + ".py"), "w").write(comment_to_doc(s))


def main():
    gen_arms()
    import ast
    header = open(os.path.join(HERE, "template_header.py")).read()
    h_lines = header.count("\n")
    arms = sorted(f[:-3] for f in os.listdir(os.path.join(HERE, "arms")) if f.endswith(".py"))
    default = open(os.path.join(HERE, "arms", DEFAULT + ".py")).read()
    template = header + default
    open(os.path.join(HERE, "custom_template.py"), "w").write(template)
    t_lines = template.count("\n")
    for arm in arms:
        body = open(os.path.join(HERE, "arms", arm + ".py")).read()
        ast.parse(body)
        doc = (ast.get_docstring(ast.parse(body)) or arm).split("\n")[0]
        src = ('"""Baseline ' + arm + ' (replaces the editable region of ' + FILE + ').\n\n'
               + doc.replace('"""', "'''") + '\n"""\n'
               f"_FILE = {FILE!r}\n\n_CONTENT = {body!r}\n\n"
               "OPS = [\n    {\n        \"op\": \"replace\",\n        \"file\": _FILE,\n"
               f"        \"start_line\": {h_lines + 1},\n        \"end_line\": {t_lines},\n"
               "        \"content\": _CONTENT,\n    },\n]\n")
        open(os.path.join(HERE, arm + ".edit.py"), "w").write(src)
    import json
    cpath = os.path.join(os.path.dirname(HERE), "config.json")
    cfg = json.load(open(cpath))
    for f in cfg["files"]:
        if f["filename"] == FILE:
            f["edit"] = [{"start": h_lines + 1, "end": t_lines}]
    json.dump(cfg, open(cpath, "w"), indent=1)
    print(f"template {t_lines} lines (editable {h_lines + 1}-{t_lines}); edits: {', '.join(arms)}")


if __name__ == "__main__":
    main()
