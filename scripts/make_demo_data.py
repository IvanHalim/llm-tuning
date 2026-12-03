"""Regenerate the original, license-free synthetic fixtures; never fetches data."""
from itertools import product
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['amber','birch','cedar','delta','ember','fern','glen','hazel','iris','jade','kiwi','lake',
         'maple','nova','olive','pine','quartz','reed','sage','teal','umber','vale','willow','yew']
DEVICES = ['display','sensor','router','camera','printer','server']
STATES = {'normal': ' keep running.', 'hot': ' inspect fan.',
          'offline': ' check cable.', 'slow': ' inspect logs.'}

def save(name, records, description, seed):
    rng = random.Random(seed)
    rng.shuffle(records)
    n = len(records)
    a, b = int(n * 0.75), int(n * 0.875)
    out = {'description': description,
           'splits': {'train': records[:a], 'validation': records[a:b], 'test': records[b:]}}
    p = ROOT / 'src' / 'llm_tuning' / 'resources' / f'{name}.json'
    p.write_text(json.dumps(out, indent=2) + '\n')
    print(name, {k: len(v) for k,v in out['splits'].items()})

if __name__ == '__main__':
    language, instructions = [], []
    for name, device, state in product(NAMES, DEVICES, STATES):
        action = STATES[state].strip()
        language.append({'text': f'The {name} {device} is {state}. The operator will {action} '
                         f'A daily report describes the {device} and records its status. '
                         f'The team checks the {name} unit before the next shift.'})
        instructions.append({'prompt': f'Unit {name}, {device}, status {state}.\nAction:',
                             'response': STATES[state]})
    save('language', language, 'Original synthetic device reports. Shared grammar; held-out name/device/state combinations. Not a natural-language benchmark.', 902)
    save('instructions', instructions, 'Original synthetic status-to-action task. Response-only loss. Shared templates; held-out combinations, not held-out task rules.', 1804)
