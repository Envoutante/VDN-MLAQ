"""价值认证的探索分配（改进点二）。

一个 case 以标注最优步数完成后，永久记忆里从它起点出发的最短路线长度等于标注最优步数，
路线上第 k 步前的状态的最优剩余步数就确定为 optimal_steps - k（记忆只增不减，此后也不会变）。
这些状态记入永久记忆的 `certified` 表，跨 case 累积。v6 起按目标分表（目标 -> {状态: 最优剩余步数}）：
最优剩余步数只对该目标成立，各案例目标不同的任务（Blocks World、Sandwich）不能共用。

想象时，临时树中已认证的状态：
- 去掉虚拟子节点并标记为动作已穷尽，UCB 不会再在此调用 LLM 扩展（包括按建议的定向扩展）；
- 若还没有已知边，就把永久记忆中从该状态出发的最短路线接入临时树，沿途状态同样认证。
已认证状态的最优后续已在记忆中，任何新提案最多与之持平，所以这样做不会让路线变差。
标注最优步数与 MLAQ 原算法判定"已最优、停止搜索"所用的是同一信息。
"""

from prompting.lang_tree import preprocess_action, preprocess_state

GOAL_KEYED = True
_NOTHING = preprocess_action('nothing')
_EXCLUDED_ACTIONS = ('action_virtual', _NOTHING)


def _special_states():
    return {preprocess_state('Success'), preprocess_state('Failure')}


def memory_route(tree, start, target, max_len=40):
    """永久记忆中从 start 到 target 的最短路线，返回 [(s, a, s'), ...]；不存在返回 None。

    调用前需对 tree 执行 compute_values(target)：价值沿路线严格递减（每步乘 0.995），按价值贪心不会成环。
    """
    special = _special_states()
    node = tree.get_node(start)
    edges = []
    while node is not None and node.state != target:
        if len(edges) >= max_len:
            return None
        options = [c for c in node.children
                   if c['action'] not in _EXCLUDED_ACTIONS and c['child'].state not in special]
        if not options:
            return None
        best = max(options, key=lambda c: c['child'].value)
        if best['child'].value <= 0:
            return None
        edges.append((node.state, best['action'], best['child'].state))
        node = best['child']
    return edges if node is not None else None


def certify_solved_route(prompter, initial_state_desp, target_state_desp, optimal_steps):
    """case 以标注最优步数完成后调用：认证起点出发的记忆最短路线上的各状态，返回新增或收紧的条目数。"""
    tree = prompter.lang_tree
    target, start = preprocess_state(target_state_desp), preprocess_state(initial_state_desp)
    if tree.get_node(target) is None or tree.get_node(start) is None:
        return 0
    tree.compute_values(target_state=target, loop=max(30, optimal_steps + 5))
    route = memory_route(tree, start, target)
    if route is None or len(route) != optimal_steps:
        prompter.log(f'cert: memory route length {None if route is None else len(route)} '
                     f'!= optimal {optimal_steps}; nothing certified')
        return 0
    added, table = 0, tree.certified.setdefault(target, {})
    for k, (state, _, _) in enumerate(route):
        remaining = optimal_steps - k
        if table.get(state, 10 ** 9) > remaining:
            table[state] = remaining
            added += 1
    prompter.log(f'cert: certified {added} states (table size {len(table)} for this goal)')
    return added


def _counts(prompter):
    counts = getattr(prompter, 'cert_counts', None)
    if counts is None:
        counts = prompter.cert_counts = {'virtual_removed': 0, 'adopted_edges': 0}
    return counts


def _close_temp_state(prompter, state):
    """已认证状态：去掉虚拟子节点、标记动作已穷尽，使 UCB 不再在此调用 LLM。"""
    temp = prompter.temp_lang_tree
    node = temp.get_node(state)
    if node is None:
        return
    if any(c['action'] == 'action_virtual' for c in node.children):
        temp.remove_node(state, 'action_virtual', virtual=True)
        _counts(prompter)['virtual_removed'] += 1
    node.action_exhausted = True


def apply_to_temp_tree(prompter, target_state_desp):
    """在每次刷新临时树（fill_temp_lang_tree）末尾、计算 UCB 之前调用。"""
    tree, temp = prompter.lang_tree, prompter.temp_lang_tree
    target = preprocess_state(target_state_desp)
    cert = tree.certified.get(target)
    if not cert:
        return
    pending = [n.state for n in list(temp.nodes) if cert.get(n.state, 0) >= 1]
    if not pending:
        return
    values_ready = False
    for state in pending:
        _close_temp_state(prompter, state)
        node = temp.get_node(state)
        if any(c['action'] != 'action_virtual' for c in node.children):
            continue
        if not values_ready:
            tree.compute_values(target_state=target, loop=30)
            values_ready = True
        route = memory_route(tree, state, target)
        if route is None or len(route) != cert[state]:
            prompter.log(f'cert: no certified memory route from a certified state (length '
                         f'{None if route is None else len(route)} vs {cert[state]}); left unchanged')
            continue
        remaining = cert[state]
        for s, action, s_next in route:
            temp.update(transition=[s, action, s_next])
            remaining -= 1
            next_node = temp.get_node(s_next)
            if next_node.visit_num == 0:
                next_node.visit_num = 1
            if s_next != target:
                if cert.get(s_next, 10 ** 9) > remaining:
                    cert[s_next] = remaining
                _close_temp_state(prompter, s_next)
            _counts(prompter)['adopted_edges'] += 1
            prompter.temp_memory_ratio['memory_count'] += 1
        target_node = temp.get_node(target)
        if target_node is not None and target_node.get_child(_NOTHING) is None:
            temp.update(transition=[target, 'nothing', 'Success'])
            temp.remove_node(target, 'action_virtual', virtual=True)
            success_node = temp.get_node('Success')
            if success_node.visit_num == 0:
                success_node.visit_num = 1
            success_node.value = 1
