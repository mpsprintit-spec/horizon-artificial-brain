#!/usr/bin/env python3
import json
import pathlib
import random

root = pathlib.Path(__file__).resolve().parent
protocol = json.loads((root / 'protocol.json').read_text())


def panel(name, size, seed, shift=0):
    rng = random.Random(seed)
    environments = []
    for index in range(size):
        need = index % 4
        signs = [rng.choice([-1, 1]) for _ in range(2)]
        state = [s * rng.uniform(.14 + shift, .23 + shift) for s in signs]
        gaps = []
        for channel in range(2):
            band = ('boundary_band' if name == 'boundary' else
                    'far_band' if need & (1 << channel) else 'near_band')
            gaps.append(rng.uniform(*protocol[band]))
        goals = [x + s * gap for x, s, gap in zip(state, signs, gaps)]
        environments.append(dict(
            ID=f'credit-{name}-{index:03d}', Group=name,
            Heat=[state[0], state[0] + rng.uniform(-.035, .035)],
            Fluid=[state[1], state[1] + rng.uniform(-.04, .04)],
            Goal=goals, Meter=rng.uniform(-.62, -.31) if name == 'train' else rng.uniform(.30, .67),
            Stroke=-.06 / .22 * state[1] + rng.uniform(-.02, .02),
            Dwell=rng.uniform(.24, .53), History=-1 if name == 'train' else 1,
            Cost=protocol['cost_per_forecast'],
        ))
    rng.shuffle(environments)
    # Latin blocks vary the phase of runtime exploration without consulting the world.
    for i, env in enumerate(environments):
        env['Sample'] = ((i % 4) + .5) / 4
    return environments


for offset, (name, count, shift) in enumerate([
    ('train', 100, 0), ('development', 24, .009), ('held', 64, .03),
    ('boundary', 16, .02), ('missing', 8, .02),
]):
    data = panel(name, count, protocol['generator_seed'] + offset, shift)
    (root / f'{name}.json').write_text(json.dumps(data, indent=2) + '\n')
