#!/usr/bin/env python3
"""Campaign integrity checks and sandbox settings for the Codex driver.

The legacy PreToolUse adapter below is only for the archived Claude settings.
Codex uses an OS sandbox, not the adapter's command parser.

Enforces, before a tool runs:
  * nothing outside AGENT_ROOT is deleted, moved, overwritten, truncated or
    chmod'ed (rm, mv, cp/rsync/ln/install targets, redirections, tee, sed -i,
    dd of=, find -delete, git clean/reset/checkout ...), also through ssh and
    bash -c;
  * CLAUDE.md and the human-owned (frozen) package files are never edited, and
    nothing is done once any of them has changed since approval;
  * cluster use and CPU baseline jobs on BASELINE_HOST go through
    bin/submit_job.sh; scancel/kill only for the agent's own jobs (anything
    else through bin/cancel_job.sh); mail only through bin/notify.sh;
  * no sudo, no force-push or push to main, commit subjects <= 72 chars;
  * no package installs into environments outside AGENT_ROOT.

It is a backstop, not a sandbox: code run by python/R can still do anything,
which is why AGENT_BRIEF.md also states the rules and the frozen-file manifest
is re-checked on every tool call.
"""
import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

# Keep the invoking path until checkout validation. Resolving a linked hooks/
# here would make a recovery checkout look like the original installation.
GA = Path(os.path.abspath(__file__)).parent.parent
ROOT = GA.parent
HOME = Path.home()
STATE = GA / "state"
SAFE_SINKS = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}
# Required even on first approval or reapproval. A glob alone silently accepts
# a missing file when the new manifest is computed from a damaged checkout.
REQUIRED = {
    "AGENT_BRIEF.md", "STATS_PLAN.md", "PRIORITY.md", "README.md", "config.env",
    "analysis/collect_metrics.py", "analysis/evaluate.py", "analysis/stage_timing.py",
    "analysis/validation_attempt.py", "analysis/flexref_revision.py", "analysis/model_identity.py",
    "analysis/parity_attempt.py",
    "analysis/out/per_run_stage_seconds.csv",
    "runs/emref/eval/scripts/em_validation.sh", "runs/emref/eval/scripts/em_val_post.sh",
    "runs/emref/eval/scripts/em_attempt.py",
    "runs/flexref/eval/scripts/fr_validation.sh", "runs/flexref/eval/scripts/fr_val_post.sh",
    "runs/flexref/eval/scripts/fr_attempt.py",
    "runs/stage0_baseline/eval/scripts/prep_arm.py",
    "panels/dev_pairs.txt", "panels/validation_pairs.txt", "panels/pair_index.csv",
    "bin/approve_plan.sh", "bin/cancel_job.sh", "bin/codex_driver.py", "bin/commit.sh",
    "bin/gpu_util.py", "bin/ledger.py", "bin/notify.sh", "bin/run_agent.sh",
    "bin/submit_job.sh", "bin/wait_job.sh", "hooks/guard.py", "hooks/token_watch.py",
    "claude/settings.json", "claude/stage_prompt.md", "codex/stage_prompt.md",
}
CONTROL_DIRS = ("bin", "hooks", "panels", "claude", "codex")
PROJECT_RULES = ("CLAUDE.md", "AI-POLICY.md")
FROZEN_GLOBS = sorted(REQUIRED) + [f"{d}/*" for d in CONTROL_DIRS] + [
    "STOP", "state/approvals.json", "state/ledger.json", "state/ledger.lock", "state/submit.lock",
    "state/DECISIONS.md", "state/token_usage.json", "state/codex_usage.json",
]
SEP = {";", "&&", "||", "|", "&", "(", ")", "|&", ";;", "\n"}
REDIR = {">", ">>", ">|", "&>", "&>>", "<>"}
DESTRUCTIVE_ALL = {"rm", "rmdir", "unlink", "shred", "truncate", "chmod", "chown",
                   "chgrp", "chattr", "setfacl"}
DEST_ONLY = {"cp", "rsync", "ln", "install", "scp"}
WRAPPERS = {"sudo", "nohup", "time", "nice", "ionice", "env", "command", "builtin",
            "exec", "timeout", "stdbuf", "srun"}


class Deny(Exception):
    pass


def frozen_files():
    out = set()
    for g in FROZEN_GLOBS:
        out |= {p.resolve() for p in GA.glob(g)
                if p.is_file() and "__pycache__" not in p.parts}
    return out | {(ROOT / name).resolve() for name in ("CLAUDE.md", "AGENTS.md")}


def is_frozen(p):
    if p.name == "CLAUDE.md" or p in frozen_files():
        return True
    try:
        rel = str(p.relative_to(GA.resolve()))
    except ValueError:
        return False
    return any(fnmatch.fnmatch(rel, g) for g in FROZEN_GLOBS)


def resolve(tok, cwd):
    """Absolute real path for a literal path token, or None if not literal."""
    if any(c in tok for c in "`$") and not tok.startswith(("$HOME", "${HOME}")):
        return None
    tok = tok.replace("${HOME}", str(HOME)).replace("$HOME", str(HOME))
    tok = os.path.expanduser(tok)
    glob_at = min([i for i, c in enumerate(tok) if c in "*?["] or [len(tok)])
    tok = tok[:glob_at] or "."
    if not os.path.isabs(tok):
        if cwd is None:
            return None
        tok = os.path.join(cwd, tok)
    return Path(os.path.realpath(tok))


def inside(p):
    return p is not None and (p == ROOT or ROOT in p.parents)


def need_inside(tok, cwd, why):
    if tok in SAFE_SINKS or tok.startswith("/dev/fd/"):
        return
    p = resolve(tok, cwd)
    if p is None:
        raise Deny(f"{why}: '{tok}' is not a literal path. Use a literal absolute "
                   f"path inside {ROOT} for anything that deletes or overwrites.")
    if not inside(p):
        raise Deny(f"{why}: '{tok}' resolves to {p}, outside {ROOT}. The agent may "
                   "only delete or overwrite files inside haddock3_gpu.")
    if is_frozen(p) and why != "read":
        raise Deny(f"{why}: {p} is human-owned (frozen); you may not change it.")


def strip_heredocs(cmd):
    out, lines, i = [], cmd.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = re.search(r"<<-?\s*(['\"]?)(\w+)\1", line)
        i += 1
        if m:
            while i < len(lines) and lines[i].strip() != m.group(2):
                i += 1
            i += 1
    return "\n".join(out)


OPS = sorted(["&&", "||", ";;", "|&", ">>", "&>>", "&>", ">&", "<&", "<<<", "<<-",
              "<<", ">|", "<>", ";", "&", "|", "(", ")", "<", ">"], key=len, reverse=True)


def split_ops(t):
    """shlex glues adjacent punctuation ('); ' -> ');'): split into operators."""
    if not t or any(c not in ";&|()<>" for c in t):
        return [t]
    out = []
    while t:
        op = next(o for o in OPS if t.startswith(o))
        out.append(op)
        t = t[len(op):]
    return out


def tokens(cmd):
    text = strip_heredocs(cmd).replace("\n", " ; ").replace("`", " ; ")
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>")
    lex.whitespace_split = True
    lex.commenters = ""
    return [p for t in lex for p in split_ops(t)]


PY_DELETE = re.compile(r"rmtree|os\.remove|os\.unlink|\.unlink\(|os\.rmdir|"
                       r"shutil\.move|os\.rename|os\.replace|file\.remove|unlink\(")


def check_inline_code(cmd):
    """Heuristic for python -c / R -e deletions naming paths outside the root."""
    if not PY_DELETE.search(cmd):
        return
    for m in re.finditer(r"""['"]((?:/|~)[^'"\s]*)['"]""", cmd):
        p = resolve(m.group(1), None)
        if p is not None and not inside(p) and str(p) not in SAFE_SINKS:
            raise Deny(f"inline code deletes/moves files and names {p}, outside "
                       f"{ROOT}. Only touch files inside haddock3_gpu.")


def segments(toks):
    seg = []
    for t in toks:
        if t in SEP:
            if seg:
                yield seg
            seg = []
        else:
            seg.append(t)
    if seg:
        yield seg


def nonopts(args):
    out, after = [], False
    for a in args:
        if a == "--":
            after = True
        elif after or not a.startswith("-"):
            out.append(a)
    return out


def check_git(args, cwd):
    gdir = cwd
    while args and args[0].startswith("-"):
        if args[0] == "-C" and len(args) > 1:
            gdir = str(resolve(args[1], cwd) or "")
            args = args[2:]
        elif args[0] in ("-c",):
            args = args[2:]
        else:
            args = args[1:]
    if not args:
        return
    sub, rest = args[0], args[1:]
    readonly = {"status", "log", "diff", "show", "rev-parse", "ls-remote", "ls-files",
                "fetch", "describe", "blame", "branch", "tag", "remote", "config",
                "grep", "shortlog", "cat-file", "merge-base", "stash", "worktree"}
    in_root = inside(resolve(gdir, None) if gdir else None)
    if not in_root and sub not in readonly:
        raise Deny(f"git {sub} outside {ROOT} is not allowed.")
    if sub == "config" and any(a in ("--global", "--system") for a in rest):
        raise Deny("git config --global/--system changes files outside haddock3_gpu.")
    if sub == "push":
        if any(a in ("-f", "--force", "--force-with-lease", "--delete", "-d", "--mirror")
               or a.startswith("--force") or a.startswith(":") for a in rest):
            raise Deny("force/delete pushes are not allowed.")
        if any(re.search(r"(^|:)(main|master)$", a) for a in nonopts(rest)):
            raise Deny("push only to the gpu-dev branch, never main/master.")
    if sub == "commit":
        for i, a in enumerate(rest):
            if a in ("-m", "--message") and i + 1 < len(rest):
                first = rest[i + 1].split("\n")[0]
                if len(first) > 72:
                    raise Deny(f"commit subject is {len(first)} chars; keep it <= 72 "
                               "and concise (use bin/commit.sh).")
                break


def check_segment(seg, cwd, depth):
    """Check one simple command. Returns the new cwd (cd tracking)."""
    # redirections
    i, words = 0, []
    while i < len(seg):
        t = seg[i]
        if t in REDIR or (t == ">&" and i + 1 < len(seg) and not seg[i + 1].isdigit()
                          and seg[i + 1] != "-"):
            if i + 1 < len(seg):
                need_inside(seg[i + 1], cwd, "redirect")
            i += 2
            continue
        if t in (">&", "<&", "<", "<<", "<<<", "<<-"):
            i += 2
            continue
        if re.fullmatch(r"\d+", t) and i + 1 < len(seg) and seg[i + 1] in REDIR | {">&", "<"}:
            i += 1
            continue
        words.append(t)
        i += 1
    # strip env assignments and wrappers
    while words and (re.fullmatch(r"[A-Za-z_]\w*=.*", words[0]) or
                     os.path.basename(words[0]) in WRAPPERS):
        w = os.path.basename(words[0])
        if w == "sudo":
            raise Deny("sudo is not allowed.")
        if w == "srun":
            raise Deny("use bin/submit_job.sh for any cluster job.")
        words = words[1:]
        if w == "timeout" and words:
            while words and words[0].startswith("-"):
                words = words[1:]
            words = words[1:]  # duration
        elif w in ("nice", "ionice", "env", "stdbuf"):
            while words and words[0].startswith("-"):
                words = words[1:]
    if not words:
        return cwd
    cmd, args = os.path.basename(words[0]), words[1:]

    if cmd == "cd":
        tgt = nonopts(args)
        return str(resolve(tgt[0], cwd)) if tgt and resolve(tgt[0], cwd) else (
            str(HOME) if not tgt else None)
    if cmd in ("bash", "sh", "zsh") and "-c" in args:
        k = args.index("-c")
        if k + 1 < len(args):
            check_command(args[k + 1], cwd, depth + 1)
        return cwd
    if cmd == "ssh":
        j = 0
        while j < len(args) and args[j].startswith("-"):
            j += 2 if args[j] in ("-o", "-i", "-p", "-l", "-F", "-J", "-L", "-R",
                                  "-D", "-W", "-E", "-c", "-m", "-b") else 1
        remote = " ".join(args[j + 1:])
        if remote:
            check_command(remote, str(HOME), depth + 1)
        return cwd
    if cmd in ("sbatch", "salloc", "srun"):
        raise Deny("submit cluster jobs only with gpu_agent/bin/submit_job.sh "
                   "(it enforces the try budget and GPU monitoring).")
    if cmd == "scancel":
        if any(a.startswith("-") for a in args) or not args:
            raise Deny("scancel takes explicit job ids of the agent's own jobs only.")
        r = subprocess.run([sys.executable, str(GA / "bin/ledger.py"), "owns-job", *args])
        if r.returncode != 0:
            raise Deny(f"job(s) {args} were not submitted by the agent; never cancel "
                       "the user's jobs.")
        return cwd
    if cmd == "kill":
        # This host is shared with the user's own processes: only probes and
        # the shell's own job specs; agent jobs are cancelled by cancel_job.sh,
        # which checks the ledger and that the process group is still the job.
        ok = (args[:1] == ["-0"] or args in (["-l"], ["-L"])
              or (args and all(re.fullmatch(r"%\d*|\$!", a) for a in args
                               if not re.fullmatch(r"-(\d+|[A-Z]+|s|SIG[A-Z]+)", a))
                  and any(re.fullmatch(r"%\d*|\$!", a) for a in args)))
        if not ok:
            raise Deny("kill only %N job specs or $! of this shell; cancel agent "
                       "jobs with gpu_agent/bin/cancel_job.sh <jobid>.")
        return cwd
    if cmd == "setsid":
        raise Deny("start long-running work with gpu_agent/bin/submit_job.sh "
                   f"(it caps cores on the shared host).")
    if cmd in ("mail", "mailx", "sendmail", "mutt"):
        raise Deny("send email only with gpu_agent/bin/notify.sh.")
    if cmd in ("approve_plan.sh",) or "approve_plan" in cmd:
        raise Deny("approve_plan.sh is for the human user only.")
    if cmd in ("pkill", "killall", "crontab", "at", "reboot", "shutdown"):
        raise Deny(f"{cmd} is not allowed (could affect the user's processes).")
    if cmd == "git":
        check_git(args, cwd)
        return cwd
    if cmd in DESTRUCTIVE_ALL:
        paths = nonopts(args)
        if cmd in ("chmod", "chown", "chgrp") and paths:
            paths = paths[1:]
        if cmd == "truncate":
            paths = [a for a in nonopts(args) if not re.fullmatch(r"[+-<>/%]?\d+[KMGkmg]?", a)]
        for p in paths:
            need_inside(p, cwd, cmd)
        return cwd
    if cmd == "mv":
        for p in nonopts(args):
            need_inside(p, cwd, "mv")
        return cwd
    if cmd in DEST_ONLY:
        ps = nonopts(args)
        if cmd == "rsync" and any(a.startswith("--delete") or a.startswith("--remove")
                                  for a in args):
            for p in ps:
                need_inside(p.split(":", 1)[-1], cwd, "rsync --delete/--remove")
        if ps:
            dest = ps[-1].split(":", 1)[-1] if cmd in ("rsync", "scp") else ps[-1]
            if "-t" in args or "--target-directory" in args:
                k = args.index("-t") if "-t" in args else args.index("--target-directory")
                dest = args[k + 1]
            need_inside(dest, cwd, f"{cmd} destination")
        return cwd
    if cmd == "tee":
        for p in nonopts(args):
            need_inside(p, cwd, "tee")
        return cwd
    if cmd == "dd":
        for a in args:
            if a.startswith("of="):
                need_inside(a[3:], cwd, "dd of=")
        return cwd
    if cmd in ("sed", "perl") and any(a == "-i" or a.startswith("-i") or
                                      a == "--in-place" for a in args):
        # every operand after the script, whether or not the file exists yet
        # (sed -i on a missing file is how a new CLAUDE.md could appear)
        ps = nonopts(args)
        for p in ps[1:] if cmd == "sed" else ps:
            need_inside(p, cwd, f"{cmd} -i")
        return cwd
    if cmd == "find" and any(a in ("-delete", "-exec", "-execdir", "-ok") for a in args):
        if any(a in ("-delete",) for a in args) or re.search(
                r"-(exec|execdir|ok)\s+(rm|mv|shred|unlink|truncate)\b", " ".join(args)):
            starts = []
            for a in args:
                if a.startswith("-") or a in ("(", "!"):
                    break
                starts.append(a)
            for p in starts or ["."]:
                need_inside(p, cwd, "find -delete/-exec rm")
        return cwd
    if cmd == "xargs" and any(os.path.basename(a) in DESTRUCTIVE_ALL | {"mv"} for a in args):
        raise Deny("xargs with rm/mv hides the paths; list literal paths inside "
                   "haddock3_gpu, or use find <dir-inside-haddock3_gpu> -delete.")
    if cmd in ("conda", "mamba", "micromamba"):
        if any(a in ("install", "remove", "uninstall", "update", "upgrade", "create",
                     "clean", "env") for a in args):
            if args and args[0] == "clean":
                raise Deny("conda clean deletes shared caches.")
            pfx = [args[k + 1] for k, a in enumerate(args[:-1]) if a in ("-p", "--prefix")]
            if not pfx:
                raise Deny("conda changes need -p <prefix> inside haddock3_gpu "
                           "(the agent env is gpu_agent/env).")
            for p in pfx:
                need_inside(p, cwd, "conda prefix")
        return cwd
    if cmd in ("pip", "pip3") or (cmd.startswith("python") and args[:2] == ["-m", "pip"]):
        sub = [a for a in (args[2:] if cmd.startswith("python") else args)
               if not a.startswith("-")][:1]
        if sub and sub[0] in ("install", "uninstall"):
            exe = resolve(words[0], cwd) if "/" in words[0] else None
            tgt = [args[k + 1] for k, a in enumerate(args[:-1])
                   if a in ("--prefix", "--target", "-t")]
            if "--user" in args or not (inside(exe) or (tgt and all(
                    inside(resolve(t, cwd)) for t in tgt))):
                raise Deny("pip install/uninstall only with the agent env: "
                           f"{GA}/env/bin/python -m pip ... (never --user or other envs).")
        return cwd
    return cwd


def check_command(cmd, cwd, depth=0):
    if depth > 4:
        raise Deny("command nesting too deep to check.")
    check_inline_code(cmd)
    try:
        toks = tokens(cmd)
    except ValueError as e:
        raise Deny(f"could not parse the command safely ({e}); simplify it or write "
                   "a script inside haddock3_gpu and run that.")
    for seg in segments(toks):
        cwd = check_segment(seg, cwd, depth)


SECRET_MARKERS = (".config/h3gpu", "claude_oauth_token", "CLAUDE_CODE_OAUTH_TOKEN",
                  "OPENAI_API_KEY", "CODEX_API_KEY", ".codex/auth.json",
                  "ANTHROPIC_API_KEY", ".credentials.json", ".git-credentials", "/.ssh/")


def check_secrets(cmd):
    """The session runs with the user's Claude token in its environment and
    pushes to GitHub: never print or copy a credential."""
    for m in SECRET_MARKERS:
        if m in cmd:
            raise Deny(f"commands may not touch credentials ({m}).")
    for seg in re.split(r"[;&|\n]+", cmd):
        w = seg.split()
        if w and os.path.basename(w[0]) in ("env", "printenv") and (
                len(w) == 1 or all(a.startswith("-") for a in w[1:])):
            raise Deny("do not dump the environment (it holds credentials); "
                       "echo the one variable you need.")
        if w in (["set"], ["export"], ["export", "-p"], ["declare", "-x"], ["declare", "-p"]):
            raise Deny("do not dump the environment (it holds credentials).")


def project_rules():
    """Read both policy blobs from one revision. Never change or copy CLAUDE.md."""
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                       stderr=subprocess.PIPE)

    try:
        revision = git("rev-parse", "--verify", "refs/heads/main^{commit}").strip().decode()
        return {f"main:{name}": git("cat-file", "blob", f"{revision}:{name}")
                for name in PROJECT_RULES}
    except subprocess.CalledProcessError as exc:
        raise ValueError("local main and both project policy files are required") from exc


def manifest(rules=None):
    """Return a complete inventory or fail before an approval can be replaced."""
    paths = {name: GA / name for name in REQUIRED}
    paths["../AGENTS.md"] = ROOT / "AGENTS.md"
    for directory in CONTROL_DIRS:
        base = GA / directory
        if base.is_symlink():
            raise ValueError(f"symlink in frozen path: {base}")
        for parent, dirs, files in os.walk(base, onerror=_walk_error):
            for entry in dirs + files:
                path = Path(parent) / entry
                if path.is_symlink():
                    raise ValueError(f"symlink in frozen path: {path}")
            if "__pycache__" in dirs:
                dirs.remove("__pycache__")
            for entry in files:
                name = (Path(parent) / entry).relative_to(GA).as_posix()
                if name not in REQUIRED:
                    raise ValueError(f"unexpected protected file: {name}")
    result = {}
    for name, path in sorted(paths.items()):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or non-regular frozen file: {name}")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if rules is None:
        rules = project_rules()
    for name in PROJECT_RULES:
        key = f"main:{name}"
        result[key] = hashlib.sha256(rules[key]).hexdigest()
    return result


def _walk_error(error):
    raise error


def manifest_ok(rules=None):
    try:
        expected = json.loads((STATE / "approvals.json").read_text())["manifest"]
        actual = manifest(rules)
        if not isinstance(expected, dict):
            raise ValueError("invalid manifest")
        diff = sorted(k for k in expected.keys() | actual.keys()
                      if k not in actual or expected.get(k) != actual[k])
        return not diff, ", ".join(diff) if diff else None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as e:
        return False, str(e)


def check_checkout():
    """Reject a relocated checkout before the shell can rebind GA via config.env."""
    if Path(__file__).resolve() != GA / "hooks/guard.py":
        raise ValueError("symlink in campaign guard path")
    if any(k in os.environ for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                     "GIT_COMMON_DIR")):
        raise ValueError("refusing Git checkout environment overrides")
    for path in (GA / "bin", GA / "config.env", STATE, GA / "logs", GA / "runs",
                 *STATE.glob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in campaign checkout: {path}")
    config = {}
    for line in (GA / "config.env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key in ("AGENT_ROOT", "GA", "GIT_BRANCH"):
            (config[key],) = shlex.split(value, comments=True)
    if (config.get("AGENT_ROOT") != str(ROOT)
            or config.get("GA", "$AGENT_ROOT/gpu_agent") not in
            ("$AGENT_ROOT/gpu_agent", "${AGENT_ROOT}/gpu_agent", str(GA))):
        raise ValueError("expected the configured campaign checkout")
    git = ["git", "--no-optional-locks", "-C", str(ROOT)]
    top = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip()
    if Path(top) != ROOT:
        raise ValueError("unexpected Git checkout root")
    branch = subprocess.check_output([*git, "branch", "--show-current"], text=True).strip()
    if branch != "gpu-dev" or config.get("GIT_BRANCH") != "gpu-dev":
        raise ValueError("expected branch gpu-dev")


def blockers():
    # A linked campaign must never supply even the pause state of another tree.
    check_checkout()
    reasons = []
    if os.path.lexists(GA / "STOP"):
        reasons.append("gpu_agent/STOP is present")
    ok, bad = manifest_ok()
    if not ok:
        reasons.append(f"operator approval required for frozen files: {bad}")
    return reasons


def codex_settings(executable):
    """Only src/ is writable. Keep the CLI itself readable on non-system mounts."""
    src = ROOT / "src"
    if not src.is_dir() or src.resolve() != src:
        raise ValueError("invalid src directory")
    binary = json.dumps(str(Path(executable).resolve(strict=True)))
    fs = ('{":minimal"="read",' + binary + '="read",":workspace_roots"={'
          '"."="read","src"="write",".git"="deny",".codex"="deny",".aws"="deny",'
          '"gpu_agent/logs"="deny","gpu_agent/env"="deny","gpu_agent/config.env"="deny"}}')
    return ['default_permissions="h3gpu"', 'permissions.h3gpu.filesystem=' + fs,
            'permissions.h3gpu.network.enabled=false', 'web_search="disabled"',
            'shell_environment_policy.inherit="none"',
            'shell_environment_policy.set={PATH="/usr/bin:/bin",LANG="C.UTF-8"}']


def deny(reason):
    STATE.mkdir(exist_ok=True)
    with open(STATE / "guard.log", "a") as fh:
        fh.write(f"{time.strftime('%F %T')} DENY {reason[:300]}\n")
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason": "[haddock3_gpu guard] " + reason}}))
    sys.exit(0)


def main():
    if sys.argv[1:] in (["--checkout"], ["--inventory"]):
        try:
            check_checkout()
            if sys.argv[1] == "--inventory":
                print(json.dumps(manifest(), indent=2, sort_keys=True))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
            print(e, file=sys.stderr)
            sys.exit(2)
        return
    if sys.argv[1:] == ["--check"]:
        try:
            problems = blockers()
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            problems = [str(exc)]
        for why in problems:
            print(why, file=sys.stderr)
        sys.exit(2 if problems else 0)
    # The legacy adapter can create a log and a halt marker on refusal. A
    # recovery checkout must fail before either write or a notification.
    try:
        check_checkout()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
    ev = json.load(sys.stdin)
    tool, ti = ev.get("tool_name", ""), ev.get("tool_input", {}) or {}
    cwd = ev.get("cwd") or str(ROOT)
    ok, bad = manifest_ok()
    if not ok:
        if os.path.lexists(GA / "STOP"):
            deny(f"paused, frozen files await approval: {bad}")
        flag = STATE / "tamper_notified"
        (GA / "STOP").write_text(f"frozen file changed: {bad}\n")
        if not flag.exists():
            flag.write_text(bad)
            subprocess.run([str(GA / "bin/notify.sh"), "action-needed",
                            "campaign halted: frozen file changed"],
                           input=f"{bad} no longer matches the approved manifest. "
                                 "The campaign is stopped. Inspect the change, then "
                                 "re-run bin/approve_plan.sh and delete gpu_agent/STOP.",
                           text=True, timeout=120)
        deny(f"{bad} changed after approval; the campaign is halted. End the session.")
    try:
        if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            p = ti.get("file_path") or ti.get("notebook_path") or ""
            need_inside(p, cwd, f"{tool}")
        elif tool == "Bash":
            check_secrets(ti.get("command", ""))
            check_command(ti.get("command", ""), cwd)
    except Deny as e:
        deny(str(e))
    sys.exit(0)


if __name__ == "__main__":
    main()
