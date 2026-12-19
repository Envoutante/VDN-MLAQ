"""LLM 接口配置与逐请求账本。不打印密钥与地址。

账本 requests.jsonl 每个请求一行：时间、耗时、调用类型、案例、真实 usage、本地估算的输入 token、结束原因、错误类型。
传输失败在 tools/llm_retry.py 中退避重试；重试用尽时抛 EndpointDown 中止本批次，不把空回复当作模型回答。
"""
import json
import re
import time
from pathlib import Path

import openai
import tiktoken

KINDS = (('You are an action checker', 'action_check'), ('feedback from an action checker', 'action_summary'),
         ('You are a state predictor', 'predict'), ('You are a prediction checker', 'prediction_check'),
         ('feedback from a prediction checker', 'prediction_summary'), ('Read the execution log', 'review'),
         ('Plan a route from the start state', 'replan'))
PRICE = dict(input=2.0, output=10.0)  # 美元 / 百万 token，12/17 按新接口账单标定


class EndpointDown(Exception):
    """一次调用的重试全部用尽。"""


class CaseRequestLimit(BaseException):
    """单个案例的请求数达到上限。MLAQ 的想象轮数没有上界，找不到路线时可能一直循环。

    继承 BaseException，避免被规划器里"出错就重试"的 except Exception 接住。
    """


def read_env(path):
    rows = (line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines())
    return dict(row.split('=', 1) for row in rows if '=' in row and not row.startswith('#'))


def configure(env_file, prefix):
    """prefix 如 GPT61_NEW，对应 .env 中的 <prefix>_API_KEY / <prefix>_API_BASE。"""
    env = read_env(env_file)
    openai.api_key, openai.api_base = env[f'{prefix}_API_KEY'], env[f'{prefix}_API_BASE']
    openai.proxy = {'http': '', 'https': ''}


def clean(error):
    text = re.sub(r'https?://\S+', '<url>', str(error)).replace(openai.api_key or '<none>', '<key>')
    host = (openai.api_base or '//').split('//')[1].split('/')[0]
    return (text.replace(host, '<host>') if host else text)[:160]


class Ledger:
    def __init__(self, path, create=None, case_limit=600):
        self.path, self.create = Path(path), create or openai.ChatCompletion.create
        self.encoder = tiktoken.get_encoding('cl100k_base')
        self.case_limit = case_limit
        self.start_case(None)

    def install(self):
        openai.ChatCompletion.create = self.call

    def start_case(self, case):
        self.case, self.case_requests = case, 0
        if case is not None:  # 案例中断后会从头重跑；统计时只计最后一次开始之后的请求
            self.write(dict(event='start_case', case=case, time=round(time.time(), 1)))

    def write(self, row):
        with self.path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')

    def call(self, **kwargs):
        if self.case_requests >= self.case_limit:
            raise CaseRequestLimit(f'case {self.case}: {self.case_requests} requests')
        kwargs.setdefault('request_timeout', 300)  # 读超时：长时间收不到任何数据时放弃并重试
        text = '\n'.join(message['content'] for message in kwargs['messages'])
        row = dict(time=round(time.time(), 1), case=self.case,
                   kind=next((kind for mark, kind in KINDS if mark in text), 'dialog'), local_input=len(self.encoder.encode(text)))
        start = time.time()
        try:
            stream = self.create(**kwargs)
        except Exception as error:
            self.write(dict(row, seconds=round(time.time() - start, 1), error=type(error).__name__, message=clean(error)))
            raise
        return self.read(stream, row, start)

    def read(self, stream, row, start):
        usage, finish, chars = {}, None, 0
        try:
            for chunk in stream:
                usage = chunk.get('usage') or usage
                for choice in chunk.get('choices') or []:
                    chars += len((choice.get('delta') or {}).get('content') or '')
                    finish = choice.get('finish_reason') or finish
                yield chunk
        except Exception as error:
            self.write(dict(row, seconds=round(time.time() - start, 1), error=type(error).__name__, message=clean(error)))
            raise
        details = usage.get('completion_tokens_details') or {}
        self.write(dict(row, seconds=round(time.time() - start, 1), finish=finish, chars=chars,
                        input=usage.get('prompt_tokens'), output=usage.get('completion_tokens'),
                        reasoning=details.get('reasoning_tokens'),
                        cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')))
        self.case_requests += 1


def strict_retry(module):
    """规划器里的重试函数用尽次数后改为中止批次。"""
    original = getattr(module, 'wait_before_retry', None)
    if original is None:
        raise RuntimeError(f'{module.__name__} has no transport retry; add tools/llm_retry.py first')

    def wait(attempt, reason, elapsed, **options):
        if original(attempt, reason, elapsed, **options):
            return True
        raise EndpointDown(reason)

    module.wait_before_retry = wait


def totals(path):
    """账本汇总：请求数、失败数、token 与估算费用。"""
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()] if Path(path).exists() else []
    rows = [row for row in rows if 'event' not in row]
    done = [row for row in rows if 'error' not in row]
    tokens = {key: sum(row.get(key) or 0 for row in done) for key in ('input', 'output')}
    return dict(requests=len(done), failed=len(rows) - len(done), **tokens,
                usd=round(sum(tokens[key] * PRICE[key] for key in tokens) / 1e6, 3))
