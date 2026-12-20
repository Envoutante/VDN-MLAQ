"""Overcooked-AI（Forced Coordination，400 个网格步）的统一启动入口：MLAQ、C² 各版本与 Act-only。

各算法的代码原样调用（MLAQ 家族走自己的 run_MLAQ.py --task overcooked_dialog；Act-only 用它自己的 ActOnlyRunner），
接口与账本在这里统一处理，对所有算法相同：
- 每个请求加上 .env 中 <前缀>_API_KEY / <前缀>_API_BASE（openai 0.27 支持逐请求传入），推理模型加上
  reasoning_effort（默认 low）并去掉 temperature。Overcooked 路径原本不传推理强度。
- 逐请求写批次目录的 requests.jsonl（benchmarks/endpoint.Ledger）。
- 传输失败或空回复时退避重试，重试用尽即中止（Overcooked 路径原本没有重试，一次超时就会中止整轮）。
- 单次运行的请求数上限（--max_requests）只防失控。

    $D/envs/overcooked/bin/python -m benchmarks.overcooked --algorithm mlaq --batch pilot1219
    $D/envs/overcooked/bin/python -m benchmarks.overcooked --algorithm mlaq_langmarl_v7_cert --batch pilot1219
    $D/envs/overcooked/bin/python -m benchmarks.overcooked --algorithm act_only --batch pilot1219
    $D/envs/overcooked/bin/python -m benchmarks.overcooked --selftest      # 不调用接口，检查请求改写与重试

输出：data/overcooked_dialog/forced_coordination/<算法>/<批次>/（run_0/case_0/case_result.json、requests.jsonl）。
"""
import argparse
import json
import os
import runpy
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = 'forced_coordination'
REASONING_MODELS = {'gpt-6.1-sol'}
RETRIES = (5, 10, 20, 40, 60, 60, 60)


def batch_dir(algorithm, batch):
    return ROOT / 'data' / 'overcooked_dialog' / LAYOUT / algorithm / batch


def make_create(ledger, endpoint_env, prefix, effort, sleep=time.sleep):
    """返回替换 openai.ChatCompletion.create 的函数：改写参数、记账、整段读完流式回复，失败则重试。"""
    from benchmarks.endpoint import CaseRequestLimit, EndpointDown

    key, base = endpoint_env[f'{prefix}_API_KEY'], endpoint_env[f'{prefix}_API_BASE']

    def create(**kwargs):
        kwargs.update(api_key=key, api_base=base)
        if kwargs.get('model') in REASONING_MODELS:
            kwargs.pop('temperature', None)
            kwargs['reasoning_effort'] = effort
        for attempt in range(len(RETRIES) + 1):
            try:
                chunks = list(ledger.call(**kwargs))
            except CaseRequestLimit:
                raise
            except Exception as error:  # noqa: BLE001  传输层错误：退避重试
                reason = type(error).__name__
            else:
                text = ''.join((choice.get('delta') or {}).get('content') or ''
                               for chunk in chunks for choice in chunk.get('choices') or [])
                finished = any(choice.get('finish_reason') for chunk in chunks for choice in chunk.get('choices') or [])
                if text.strip() or finished:
                    return iter(chunks)
                reason = 'empty reply'
            if attempt == len(RETRIES):
                raise EndpointDown(f'{reason} after {attempt + 1} attempts')
            sleep(RETRIES[attempt])

    return create


def install(algorithm, batch, args):
    import openai
    from benchmarks import endpoint

    directory = batch_dir(algorithm, batch)
    directory.mkdir(parents=True, exist_ok=True)
    ledger = endpoint.Ledger(directory / 'requests.jsonl', create=openai.ChatCompletion.create, case_limit=args.max_requests)
    ledger.start_case('case_0')
    openai.ChatCompletion.create = make_create(ledger, endpoint.read_env(args.env_file), args.endpoint, args.effort)
    openai.proxy = {'http': '', 'https': ''}
    return directory


def run_mlaq_family(args):
    """原样运行该算法的 run_MLAQ.py（--task overcooked_dialog），只在进程内替换请求函数。"""
    algorithm_root = ROOT / 'algorithms' / args.algorithm
    layout = runpy.run_path(str(algorithm_root / 'runtime_layout.py'))
    layout['bootstrap']()
    directory = install(args.algorithm, args.batch, args)
    sys.argv = ['run_MLAQ.py', '--task', 'overcooked_dialog', '--llm_source', args.llm, '--reasoning_effort', args.effort,
                '--epoch', f'{args.algorithm}/{args.batch}', '--num_cases', '1', '--episodes', str(args.episodes),
                '--grid_horizon', str(args.grid_horizon), '--imagination_rounds', str(args.imagination_rounds),
                '--tsteps', str(args.tsteps)]
    runpy.run_path(str(algorithm_root / 'run_MLAQ.py'), run_name='__main__')
    return directory


def run_act_only(args):
    """与 run_act_only.py 的 main 相同，只是批次目录由这里指定、接口由 install 统一处理。"""
    sys.path.insert(0, str(ROOT))
    from algorithms.act_only.llm import query_action
    from algorithms.act_only.runner import ActOnlyRunner

    directory = install('act_only', args.batch, args)
    runner_args = argparse.Namespace(llm_source=args.llm, episodes=args.episodes, grid_horizon=args.grid_horizon,
                                     temperature=1.0, data_dir=ROOT / 'data', env_file=Path(args.env_file))
    ActOnlyRunner(runner_args, directory / 'run_0' / 'case_0', query_action).run()
    return directory


def selftest():
    """不调用接口：参数改写、记账、空回复与异常的重试、重试用尽即中止。"""
    import tempfile
    from benchmarks.endpoint import EndpointDown, Ledger

    calls = []
    replies = iter([RuntimeError('down'), [], [{'choices': [{'delta': {'content': 'WAIT'}, 'finish_reason': 'stop'}],
                                                'usage': {'prompt_tokens': 3, 'completion_tokens': 1}}]])

    def fake(**kwargs):
        calls.append(kwargs)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return iter(reply)

    with tempfile.TemporaryDirectory() as tmp:
        ledger = Ledger(Path(tmp) / 'requests.jsonl', create=fake)
        create = make_create(ledger, {'X_API_KEY': 'k', 'X_API_BASE': 'b'}, 'X', 'low', sleep=lambda s: None)
        chunks = list(create(model='gpt-6.1-sol', messages=[{'role': 'user', 'content': 'hi'}], temperature=0))
        assert len(calls) == 3 and chunks[0]['choices'][0]['delta']['content'] == 'WAIT'
        assert all(c['api_key'] == 'k' and c['api_base'] == 'b' and c['reasoning_effort'] == 'low' and 'temperature' not in c
                   for c in calls)
        rows = [json.loads(line) for line in (Path(tmp) / 'requests.jsonl').read_text().splitlines()]
        assert sum('error' in r for r in rows) == 1 and sum(r.get('output') == 1 for r in rows) == 1
        other = make_create(Ledger(Path(tmp) / 'r2.jsonl', create=lambda **k: iter([])), {'X_API_KEY': 'k', 'X_API_BASE': 'b'},
                            'X', 'low', sleep=lambda s: None)
        try:
            other(model='m', messages=[{'role': 'user', 'content': 'x'}], temperature=0.5)
            raise AssertionError('should stop')
        except EndpointDown:
            pass
    print('selftest passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--algorithm', help='mlaq、mlaq_langmarl_v7_cert 等 MLAQ 家族版本，或 act_only')
    parser.add_argument('--batch')
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--grid_horizon', type=int, default=400)
    parser.add_argument('--imagination_rounds', type=int, default=2)
    parser.add_argument('--tsteps', type=int, default=40)
    parser.add_argument('--llm', default='gpt-6.1-sol')
    parser.add_argument('--effort', default='low')
    parser.add_argument('--endpoint', default='GPT61_NEW')
    parser.add_argument('--env_file', default=str(ROOT / '.env'))
    parser.add_argument('--max_requests', type=int, default=6000)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    os.environ['no_proxy'] = os.environ['NO_PROXY'] = '*'
    settings = dict(vars(args), started=datetime.now().isoformat(timespec='seconds'))
    settings.pop('env_file')
    directory = batch_dir(args.algorithm, args.batch)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'launches.jsonl').open('a', encoding='utf-8') as file:
        file.write(json.dumps(settings, ensure_ascii=False) + '\n')
    from benchmarks import endpoint
    try:
        (run_act_only if args.algorithm == 'act_only' else run_mlaq_family)(args)
        print('BATCH FINISHED', endpoint.totals(directory / 'requests.jsonl'))
    except endpoint.EndpointDown as error:
        print(f'BATCH STOPPED: endpoint down ({error})', endpoint.totals(directory / 'requests.jsonl'))
        sys.exit(1)


if __name__ == '__main__':
    main()
