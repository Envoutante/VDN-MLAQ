"""Same-step handoffs in RoCo Sort: panels that fixed teammates empty in the current step.

All robots act simultaneously, so a panel that one robot picks a cube from is free for another
robot's PLACE in the same step. The full three-robot dialog almost never proposes such moves
(1 of 348 joint proposals in the 11/25 runs), while a single-agent request with fixed teammates
proposed one in about a third of the cases where it was possible. v6 uses that operator on purpose.
Only Sort is supported; other tasks get no opportunities and no extra prompt text.
"""

import re

SORT_REACH = {'Alice': (1, 2, 3), 'Bob': (3, 4, 5), 'Chad': (5, 6, 7)}
SORT_CUBES = ('blue_square', 'pink_polygon', 'yellow_trapezoid')
_MOVE = re.compile(r'PICK\s+(\w+)\s+PLACE\s+panel(\d+)')


def cube_positions(state_desp):
    found = dict(re.findall(r'(\w+) is on panel(\d+)', state_desp or ''))
    if not all(cube in found for cube in SORT_CUBES):
        return None
    return {cube: int(found[cube]) for cube in SORT_CUBES}


def parse_move(action):
    match = _MOVE.search(action or '')
    return (match.group(1), int(match.group(2))) if match else None


def freed_panels(positions, fixed_actions):
    """{panel: (robot, cube)} for panels emptied in this step by fixed robots and not refilled by them."""
    moves = {name: parse_move(action) for name, action in fixed_actions.items()}
    targets = {move[1] for move in moves.values() if move}
    freed = {}
    for name, move in moves.items():
        if move and move[0] in positions and positions[move[0]] != move[1]:
            panel = positions[move[0]]
            if panel not in targets:
                freed[panel] = (name, move[0])
    return freed


def handoff_opportunities(state_desp, anchor_parts, agents):
    """Agents that could place onto a panel a teammate empties in this step (per the anchor joint action).

    Returns {agent: {panel: (robot, cube)}} for agents whose own anchor action does not already use the panel.
    """
    positions = cube_positions(state_desp)
    if positions is None or not anchor_parts:
        return {}
    result = {}
    for agent in agents:
        reach = SORT_REACH.get(agent)
        if reach is None or agent not in anchor_parts:
            continue
        teammates = {name: action for name, action in anchor_parts.items() if name != agent}
        own = parse_move(anchor_parts[agent])
        usable = {panel: who for panel, who in freed_panels(positions, teammates).items()
                  if panel in reach and not (own and own[1] == panel)}
        # the agent needs a cube within its reach that no teammate is moving in this step
        movable = [cube for cube, panel in positions.items() if panel in reach
                   and cube not in {parse_move(a)[0] for a in teammates.values() if parse_move(a)}]
        if usable and movable:
            result[agent] = usable
    return result


def fixed_effects_prompt(state_desp, fixed_actions):
    """Spell out what the fixed actions do to the panels in this same step."""
    positions = cube_positions(state_desp)
    if positions is None or not fixed_actions:
        return ''
    lines = []
    for panel, (name, cube) in sorted(freed_panels(positions, fixed_actions).items()):
        lines.append(f'- panel{panel} becomes empty in this step because {name} picks {cube} from it. '
                     f'A participating robot that can reach panel{panel} may PLACE a cube onto it in this same step.')
    for name, action in fixed_actions.items():
        move = parse_move(action)
        if move:
            lines.append(f'- {name} places {move[0]} onto panel{move[1]} in this step, '
                         f'so panel{move[1]} is not available as your PLACE target.')
    if not lines:
        return ''
    return '[Effects of Fixed Actions in This Step]\n' + '\n'.join(lines) + '\n'


def uses_freed_panel(state_desp, candidate_parts, asked_agents, fixed_actions):
    """Did the asked agents place onto a panel emptied by a fixed teammate in the same step?"""
    positions = cube_positions(state_desp)
    if positions is None or not candidate_parts:
        return False
    freed = freed_panels(positions, fixed_actions)
    for agent in asked_agents:
        move = parse_move(candidate_parts.get(agent, ''))
        if move and move[1] in freed:
            return True
    return False
