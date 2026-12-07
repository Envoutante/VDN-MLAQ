"""Shared helpers for the offline feasibility probes (1b: critic plan, 1c: lessons for a proposer).

- Project prompt constants are read from the source files with `ast` (no project import, nothing written there).
- Exact Sort rules come from SCR/sort_bfs.py and SCR/vf_transfer.py.
- `llm_call` mirrors new_query_once's streaming path (gpt-6.1-sol, reasoning_effort low, default temperature 1,
  request_timeout 180 s, one retry), with a hard global budget on HTTP attempts. The API key is loaded from .env
  inside this process only and is never printed, logged or saved; error texts are redacted.
"""
import ast, json, os, re, sys, threading, time

sys.dont_write_bytecode = True
SCR = '/tmp/claude-1012/-home-<user>-Miao-Model-MARL-RSIHarness/b369e967-b6c3-4774-95cc-8c5547119b20/scratchpad'
PROBE = SCR + '/probe'
_ARGV = sys.argv[:]
sys.argv = sys.argv[:1]          # sort_bfs / vf_transfer run their own main code on extra argv
sys.path.insert(0, SCR)
from sort_bfs import REACH, GOAL, CUBES, step, neighbors, vacate_fill   # noqa: E402
from vf_transfer import DIST, NEED, CAN, opt_moves, GOALST              # noqa: E402
sys.argv = _ARGV                 # restore the caller's arguments (e.g. --dry, limits)

REPO = '/path/to/MARL_RSIHarness/VDN-MLAQ'
ALG = REPO + '/algorithms/mlaq_langmarl_v4'
BATCH = '/path/to/MARL_RSIHarness_data/data/sort_dialog/mlaq_langmarl_v4/20261126_0858_gpt61sol_full'
AGENTS = ('Alice', 'Bob', 'Chad')
MODEL = 'gpt-6.1-sol'
REASONING_EFFORT = 'low'
MAX_ATTEMPTS = 250              # hard cap on HTTP attempts across all probe scripts (shared ledger)
LEDGER = PROBE + '/call_ledger.jsonl'
STREAM_GUARD = 200           # total-time guard per streamed attempt (request_timeout=180 is per read)


# ---------------------------------------------------------------- project text (read-only, via ast)
def _const_text(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and all(isinstance(v, ast.Constant) for v in node.values):
        return ''.join(v.value for v in node.values)
    raise ValueError('not a constant string')


def module_strings(path, names):
    tree = ast.parse(open(path, encoding='utf-8').read())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names and name not in out:
                out[name] = _const_text(node.value)
    return out


def method_return_string(path, func_name, var_name):
    tree = ast.parse(open(path, encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(sub.targets[0], ast.Name) and sub.targets[0].id == var_name:
                    return _const_text(sub.value)
    raise KeyError(func_name)


TF = module_strings(ALG + '/prompting/trajectory_feedback.py', {'SORT_REVIEW_CONTEXT', 'REVIEW_FORMAT'})
TASK_SORT = ALG + '/environments/rocobench/envs/task_sort.py'
SORTING_ACTION_SPACE = module_strings(TASK_SORT, {'SORTING_ACTION_SPACE'})['SORTING_ACTION_SPACE']
TASK_PROMPT = method_return_string(TASK_SORT, 'get_task_prompt', 'task_prompt')


def review_prompt(round_log, agents=AGENTS):
    """TrajectoryFeedback.review() first-review prompt (no previous advice)."""
    instruction = TF['SORT_REVIEW_CONTEXT'] + TF['REVIEW_FORMAT'].replace('{example_agent}', agents[0])
    return instruction + '\nRequired robots: ' + ', '.join(agents) + '\n\nExecution log:\n' + round_log.strip() + '\n'


def sort_rules_text():
    """task_sort.py SORTING_ACTION_SPACE: lines 57-82 verbatim (action space, template, output instructions with
    reach ranges, constraints, tips 1-4) + the [Occupied Panels] rule of line 93 (its fill-in blank removed).
    The step-by-step output template (lines 83-130) is omitted because the proposer answers with the action only."""
    lines = SORTING_ACTION_SPACE.split('\n')
    end = next(i for i, l in enumerate(lines) if l.startswith('+ [Tip 4]'))
    occ = next(l for l in lines if '[Occupied Panels]' in l)
    occ = occ.replace('list the occupied panels: []. ', '').strip()
    return '\n'.join(lines[:end + 1]) + '\n' + occ + '\n'


# ---------------------------------------------------------------- states / actions / exact rules
def state_text(s):
    return '[State]\n[Cube States]\n' + ''.join(f'{c} is on panel{p}\n' for c, p in zip(CUBES, s))


def parse_state_block(text):
    found = dict(re.findall(r'(\w+) is on panel(\d+)', text))
    if not all(c in found for c in CUBES):
        return None
    return tuple(int(found[c]) for c in CUBES)


ACTION_RE = re.compile(r'^PICK\s+(\w+)\s+PLACE\s+panel\s*(\d+)$', re.I)


def parse_agent_action(text):
    """-> ('WAIT', None) | ('PICK', (cube, panel)) | ('BAD', raw)"""
    if not isinstance(text, str):
        return ('BAD', repr(text))
    t = ' '.join(text.replace('ACTION', ' ').split()).strip().rstrip('.')
    if t.upper() == 'WAIT':
        return ('WAIT', None)
    m = ACTION_RE.match(t)
    if not m:
        return ('BAD', text)
    return ('PICK', (m.group(1), int(m.group(2))))


def check_joint(s, acts):
    """acts: dict agent -> parsed action. Returns (next_state or None, reason, joint_tuple, flags)."""
    pos = dict(zip(CUBES, s))
    joint, flags = [], []
    for a in AGENTS:
        kind, val = acts.get(a, ('BAD', 'missing'))
        if kind == 'BAD':
            return None, f'{a}: unparseable action {val!r}', None, flags
        if kind == 'WAIT':
            joint.append(None)
            continue
        cube, panel = val
        if cube not in pos:
            return None, f'{a}: unknown cube {cube}', None, flags
        if pos[cube] not in REACH[a]:
            return None, f'{a}: {cube} on panel{pos[cube]} outside reach', None, flags
        if panel not in REACH[a]:
            return None, f'{a}: panel{panel} outside reach', None, flags
        if panel == pos[cube]:
            flags.append(f'{a}: no-op place on own panel (treated as WAIT)')
            joint.append(None)
            continue
        joint.append((cube, panel))
    joint = tuple(joint)
    if not any(joint):
        return None, 'all robots WAIT', joint, flags
    nxt = step(s, joint)
    if nxt is None:
        picked = [j[0] for j in joint if j]
        targets = [j[1] for j in joint if j]
        if len(set(picked)) < len(picked):
            return None, 'same cube picked twice', joint, flags
        if len(set(targets)) < len(targets):
            return None, 'two robots place on the same panel', joint, flags
        return None, 'place onto a panel that stays occupied', joint, flags
    return nxt, 'ok', joint, flags


def is_handoff(s, joint):
    return joint is not None and step(s, joint) is not None and vacate_fill(s, joint)


def fmt_joint(joint):
    return ', '.join(f"{a}:{'WAIT' if x is None else x[0].split('_')[0] + '->' + str(x[1])}" for a, x in zip(AGENTS, joint))


# ---------------------------------------------------------------- execution log parsing
def parse_round_log(text):
    """-> (initial_state, [ (step_no, joint_text_dict, state_after) ... ], outcome_line)"""
    init = parse_state_block(text.split('Initial state:', 1)[1].split('Target state:', 1)[0])
    steps = []
    for m in re.finditer(r'------ Step (\d+) ------\nAction: \n(.*?)State: \n(.*?)(?=\n------ Step|\nRun finished|\Z)', text, re.S):
        acts = dict(re.findall(r'NAME (\w+) ACTION ([^\n]*)', m.group(2)))
        steps.append((int(m.group(1)), acts, parse_state_block(m.group(3))))
    fin = re.search(r'Run finished after (\d+) timesteps \((\w+)\)', text)
    return init, steps, (int(fin.group(1)), fin.group(2)) if fin else None


# ---------------------------------------------------------------- LLM access (budgeted, key never exposed)
_lock = threading.Lock()
_cfg = {}


def _load_env():
    env = {}
    with open(REPO + '/.env', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, _, v = line.partition('=')
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _setup():
    if not _cfg:
        import openai
        env = _load_env()
        _cfg['key'] = env['GPT61_API_KEY']
        _cfg['base'] = env.get('GPT61_API_BASE', 'http://<ENDPOINT>:3000/v1')
        _cfg['openai'] = openai
    return _cfg


def _redact(msg):
    key = _cfg.get('key')
    msg = str(msg)
    if key:
        msg = msg.replace(key, '[REDACTED]')
    msg = re.sub(r'(?i)(bearer\s+)\S+', r'\1[REDACTED]', msg)
    msg = re.sub(r'sk-[A-Za-z0-9_\-]{8,}', '[REDACTED]', msg)
    return msg[:300]


def attempts_used():
    if not os.path.exists(LEDGER):
        return 0
    with open(LEDGER) as f:
        return sum(1 for _ in f)


def _reserve_attempt(tag):
    with _lock:
        n = attempts_used()
        if n >= MAX_ATTEMPTS:
            raise RuntimeError(f'budget of {MAX_ATTEMPTS} LLM attempts exhausted')
        with open(LEDGER, 'a') as f:
            f.write(json.dumps(dict(n=n + 1, tag=tag, t=time.time())) + '\n')
        return n + 1


def _one_attempt(prompt, tag):
    cfg = _setup()
    openai = cfg['openai']
    _reserve_attempt(tag)
    t0 = time.time()
    content, usage, finish = '', None, None
    stream = openai.ChatCompletion.create(
        model=MODEL, messages=[{'role': 'user', 'content': prompt}],
        reasoning_effort=REASONING_EFFORT, stream=True, stream_options={'include_usage': True},
        request_timeout=180, api_key=cfg['key'], api_base=cfg['base'])
    for chunk in stream:
        if 'usage' in chunk and chunk['usage']:
            usage = chunk['usage']
        if len(chunk['choices']) > 0:
            choice = chunk['choices'][0]
            delta = choice.get('delta') or {}
            if delta.get('content') is not None:
                content += delta['content']
            finish = choice.get('finish_reason') or finish
        if time.time() - t0 > STREAM_GUARD:
            raise TimeoutError(f'stream exceeded {STREAM_GUARD} s')
    u = dict(usage or {})
    det = u.get('completion_tokens_details') or {}
    return dict(content=content, seconds=round(time.time() - t0, 1), finish_reason=finish,
                prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'),
                reasoning_tokens=det.get('reasoning_tokens') if isinstance(det, dict) else None)


def llm_call(prompt, tag):
    """Up to 2 attempts (retry once on error or empty content). Returns a record without any secret."""
    rec = dict(tag=tag, attempts=0, errors=[])
    for attempt in range(2):
        rec['attempts'] += 1
        try:
            res = _one_attempt(prompt, tag)
        except RuntimeError as e:
            if 'budget' in str(e):
                rec['errors'].append(str(e))
                break
            rec['errors'].append(f'{type(e).__name__}: {_redact(e)}')
            continue
        except Exception as e:      # noqa: BLE001 - report the type and a redacted message only
            rec['errors'].append(f'{type(e).__name__}: {_redact(e)}')
            continue
        rec.update(res)
        if res['content'].strip():
            break
        rec['errors'].append('empty content')
    rec.setdefault('content', '')
    return rec


def run_jobs(jobs, out_path, workers=4):
    """jobs: list of dict(key=..., prompt=..., meta=...). Skips keys already in out_path (JSONL)."""
    from concurrent.futures import ThreadPoolExecutor
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('content', '').strip():
                    done.add(r['key'])
    todo = [j for j in jobs if j['key'] not in done]
    print(f'{len(todo)} jobs to run ({len(done)} already done); attempts used so far {attempts_used()}', flush=True)

    def work(job):
        rec = llm_call(job['prompt'], job['key'])
        rec.update(key=job['key'], meta=job.get('meta', {}))
        with _lock:
            with open(out_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f"  {job['key']}: {rec['attempts']} attempt(s), {rec.get('seconds')} s, "
              f"in {rec.get('prompt_tokens')} out {rec.get('completion_tokens')} (reason {rec.get('reasoning_tokens')})"
              f"{' ERR ' + '; '.join(rec['errors']) if rec['errors'] else ''}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, todo))


def load_jsonl(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('content', '').strip() or r['key'] not in out:
                    out[r['key']] = r
    return out


def extract_json(text):
    """review()-style strict parse first; else the outermost {...}. Returns (obj or None, strict_ok)."""
    t = text.strip()
    if t.startswith(('```json\n', '```\n')) and t.endswith('```'):
        t = t.split('\n', 1)[1][:-3].strip()
    try:
        return json.loads(t), True
    except Exception:
        pass
    i, j = text.find('{'), text.rfind('}')
    if i >= 0 and j > i:
        try:
            return json.loads(text[i:j + 1]), False
        except Exception:
            return None, False
    return None, False
