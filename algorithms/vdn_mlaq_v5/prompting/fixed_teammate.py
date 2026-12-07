"""Fixed-teammate exploration credit for VDN-MLAQ v5.

v4 kept improvement statistics per (goal, full state, anchor joint action, agent). In Sort these
contexts almost never repeat, so v4 always fell back to "try every agent once" and its learned
improvement rate was never used. v5 pools the statistics per arm, where an arm is the set of agents
allowed to change the anchor action (one agent, or a pair such as a handoff between neighbours).
The pooled rate transfers across states and cases of a batch, and drives selection by UCB.
"""

from collections import Counter, defaultdict, deque
from itertools import combinations
from math import log, sqrt

from prompting.lang_tree import parse_joint_action, preprocess_state


def candidate_arms(agents):
    """Single agents first, then pairs, in the original agent order."""
    return [(agent,) for agent in agents] + list(combinations(agents, 2))


def arm_label(arm):
    return '+'.join(arm)


def select_arm(tree, pending, agents):
    """Return (arm, mode, scores): untried arms first, then improvement rate + UCB bonus."""
    arms = candidate_arms(agents)
    in_progress = Counter(event['agent'] for event in pending if event.get('agent'))
    counts = {arm: tree.arm_stats.get(arm_label(arm), (0, 0)) for arm in arms}
    effective = {arm: counts[arm][0] + in_progress[arm_label(arm)] for arm in arms}
    if any(n == 0 for n in effective.values()):
        return min(arms, key=effective.get), 'arm_cold_start', {}
    if any(n == 0 for n, _ in counts.values()):
        return min(arms, key=effective.get), 'arm_pending', {}
    total = sum(effective.values())
    scores = {arm_label(arm): successes / n + sqrt(2 * log(total) / effective[arm])
              for arm, (n, successes) in counts.items()}
    return max(arms, key=lambda arm: scores[arm_label(arm)]), 'arm_value', scores


def known_branch_steps(tree, target, if_fail):
    """Length through each known joint edge, counting the edge itself."""
    reverse = defaultdict(set)
    edges = {}
    terminal = {target, preprocess_state('Success'), preprocess_state('Failure')}
    rejected = {node.state for node in tree.nodes if node.state not in terminal and if_fail(node.state)}
    for node in tree.nodes:
        if node.state in terminal or node.state in rejected:
            continue
        for edge in node.children:
            action, successor = edge['action'], edge['child'].state
            if successor in rejected or successor in terminal - {target}:
                continue
            if parse_joint_action(action, tree.agent_names) is None:
                continue
            edges[node.state, action] = successor
            reverse[successor].add(node.state)
    dist, queue = {target: 0}, deque([target])
    while queue:
        successor = queue.popleft()
        for source in reverse[successor]:
            if source not in dist:
                dist[source] = dist[successor] + 1
                queue.append(source)
    return {edge: 1 + dist[successor] for edge, successor in edges.items() if successor in dist}


def finish_round(tree, target, attempts, if_fail):
    """Refresh branch advantages; credit each completed request once, per context and per arm."""
    if not attempts and not any(key[0] == target for key in tree.action_advantages):
        return
    steps = known_branch_steps(tree, target, if_fail)
    for event in attempts:
        if event['candidate'] is not None:
            tree.action_advantages[(*event['context'], event['agent'], event['candidate'])] = None
    for key in tree.action_advantages:
        goal, state, anchor, _, candidate = key
        if goal != target:
            continue
        old_steps = steps.get((state, anchor))
        new_steps = steps.get((state, candidate))
        advantage = None
        if old_steps is not None and new_steps is not None:
            advantage = tree.q_gamma ** (new_steps - 1) - tree.q_gamma ** (old_steps - 1)
        tree.action_advantages[key] = dict(anchor_steps=old_steps, candidate_steps=new_steps, advantage=advantage)
    for event in attempts:
        _, state, anchor = event['context']
        stat_key = (*event['context'], event['agent'])
        old_steps = steps.get((state, anchor))
        new_steps = steps.get((state, event['candidate']))
        improvement = new_steps is not None and (old_steps is None or new_steps < old_steps)
        n, successes = tree.exploration_stats.get(stat_key, (0, 0))
        tree.exploration_stats[stat_key] = (n + 1, successes + int(improvement))
        n, successes = tree.arm_stats.get(event['agent'], (0, 0))
        tree.arm_stats[event['agent']] = (n + 1, successes + int(improvement))
        event.update(anchor_steps=old_steps, candidate_steps=new_steps, improvement=improvement)
        event['advantage'] = None if event['candidate'] is None else tree.action_advantages[(*stat_key, event['candidate'])]['advantage']
