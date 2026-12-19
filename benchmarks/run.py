"""入口：用指定算法版本运行一个任务。

    python -m benchmarks.run --algorithm mlaq --task mapf --maps bays --batch 20261217_bays
    python -m benchmarks.run --algorithm mlaq_langmarl_v5_cert --task blocksworld --maps 2,4,6,8,10,12 --batch 20261217
    MUJOCO_GL=egl python -m benchmarks.run --algorithm mlaq --task sandwich --maps 6,8,10 --batch 20261217

输出在 data/<任务名>/<算法>/<批次>/run_<k>/case_<i>/，k 为 --maps 中的序号；同一批次内的案例共用记忆。
重复同一命令即断点续跑：已完成的案例跳过，记忆从最后一个完成的案例恢复。
"""
import argparse
import json
import os
import runpy
import shutil
import sys
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def task_class(name):
    from benchmarks.blocksworld import BlocksWorldTask
    from benchmarks.boxnet2 import BoxNet2Task
    from benchmarks.hospital import HospitalTask
    from benchmarks.mapf import MAPFTask
    from benchmarks.sort import SortTask
    return {cls.key: cls for cls in (MAPFTask, BoxNet2Task, HospitalTask, BlocksWorldTask, SortTask)}[name]


def load_algorithm(name):
    """把算法版本自己的包放到最前面，与该版本 run_MLAQ.py 的做法相同。"""
    layout = runpy.run_path(str(ROOT / 'algorithms' / name / 'runtime_layout.py'))
    layout['bootstrap']()
    assert layout['ALGORITHM'] == name
    return layout


def main(args):
    load_algorithm(args.algorithm)
    import openai  # noqa: F401  须在 bootstrap 之后导入规划器
    import prompting.dialog_model_prompter as prompter_module
    from benchmarks import endpoint
    from benchmarks.runner import TextRunner, last_snapshot

    os.environ['no_proxy'] = os.environ['NO_PROXY'] = '*'
    os.environ['LLM_REASONING_EFFORT'] = args.reasoning_effort
    maps = args.maps.split(',')
    env = None if args.task == 'sandwich' else task_class(args.task)(maps[0])
    epoch_id = f'{args.algorithm}/{args.batch}'
    batch_dir = ROOT / 'data' / (env.name if env else 'sandwich_dialog') / epoch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args), started=datetime.now().isoformat(timespec='seconds'))
    with (batch_dir / 'launches.jsonl').open('a', encoding='utf-8') as file:
        file.write(json.dumps(settings, ensure_ascii=False) + '\n')

    endpoint.configure(args.env_file, args.endpoint)
    ledger = endpoint.Ledger(batch_dir / 'requests.jsonl', case_limit=args.case_requests)
    ledger.install()
    endpoint.strict_retry(prompter_module)

    snapshot = last_snapshot(batch_dir, len(maps))
    if snapshot:
        for name in ('lang_tree.pth', 'memory.pth'):
            if (snapshot / name).exists():
                shutil.copy(snapshot / name, batch_dir / name)
        print(f'resume after {snapshot.relative_to(batch_dir)}')
    # 证书从案例目录的快照恢复：规划器启动时会重写批次目录下的 lang_tree.pth
    resume_tree = str(snapshot / 'lang_tree.pth') if snapshot else None
    try:
        if args.task == 'sandwich':
            from benchmarks import sandwich
            sandwich.run(args, batch_dir, epoch_id, str(ROOT / 'data'), maps, ledger, resume_tree)
        else:
            TextRunner(env, epoch_id, str(ROOT / 'data'), args.llm_source, ledger, max_steps=args.max_steps,
                       resume_tree=resume_tree).run(batch_dir, maps, limit=args.num_cases, first=args.first_case)
        print('BATCH FINISHED', endpoint.totals(ledger.path))
    except endpoint.EndpointDown as error:
        print(f'BATCH STOPPED: endpoint down ({error}); rerun the same command to resume', endpoint.totals(ledger.path))
        return 3
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', required=True)
    parser.add_argument('--task', required=True, choices=('mapf', 'boxnet2', 'hospital', 'blocksworld', 'sandwich'))
    parser.add_argument('--maps', required=True, help='逗号分隔；按顺序运行并共用记忆')
    parser.add_argument('--batch', required=True, help='批次名')
    parser.add_argument('--num_cases', type=int, help='每张地图最多跑几例（从第 first_case 例起）')
    parser.add_argument('--first_case', type=int, default=0, help='每张地图从第几例起（默认 0）；用于把同一张图的不同档拆成几条独立的序列并行')
    parser.add_argument('--max_steps', type=int, default=20, help='一次执行最多走几步')
    parser.add_argument('--case_requests', type=int, default=600, help='单个案例的请求上限，达到后记为失败')
    parser.add_argument('--endpoint', default='GPT61_NEW', help='.env 中的字段前缀')
    parser.add_argument('--env_file', default=str(ROOT / '.env'))
    parser.add_argument('--llm_source', default='gpt-6.1-sol')
    parser.add_argument('--reasoning_effort', default='low')
    arguments = parser.parse_args()
    # 语言树是互相引用的节点图，深拷贝与保存会沿路线递归，需要更大的递归深度和线程栈
    sys.setrecursionlimit(100000)
    threading.stack_size(512 * 1024 * 1024)
    code = []
    worker = threading.Thread(target=lambda: code.append(main(arguments)))
    worker.start()
    worker.join()
    sys.exit(code[0] if code else 1)
