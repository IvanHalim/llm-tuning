"""The synthetic device task. Assign the semantic key before either text rendering."""
from functools import lru_cache
from itertools import product
import random

PROTOCOL = "device-action/group-split-v2"
SPLIT_SEED = 1804
NAMES = "amber birch cedar delta ember fern glen hazel iris jade kiwi lake maple nova olive pine quartz reed sage teal umber vale willow yew".split()
DEVICES = "display sensor router camera printer server".split()
ACTIONS = {"normal": " keep running.", "hot": " inspect fan.",
           "offline": " check cable.", "slow": " inspect logs."}


def split_keys():
    keys = list(product(NAMES, DEVICES, ACTIONS))
    random.Random(SPLIT_SEED).shuffle(keys)
    train_end, val_end = len(keys) * 3 // 4, len(keys) * 7 // 8
    return {"train": keys[:train_end], "validation": keys[train_end:val_end], "test": keys[val_end:]}


def render(task, key):
    name, device, state = key
    if task == "instructions":
        return {"prompt": f"Unit {name}, {device}, status {state}.\nAction:", "response": ACTIONS[state]}
    if task != "language":
        raise ValueError(f"Unknown device fixture {task!r}")
    return {"text": f"The {name} {device} is {state}. The operator will {ACTIONS[state].strip()} "
            f"A daily report describes the {device} and records its status. "
            f"The team checks the {name} unit before the next shift."}


def dataset(task):
    descriptions = {
        "language": "Next-byte prediction on new device reports with a familiar grammar.",
        "instructions": "Response-only adaptation to a familiar status-to-action rule on unseen name/device/status triples.",
    }
    return {"description": descriptions[task], "protocol": PROTOCOL, "split_seed": SPLIT_SEED,
            "splits": {split: [render(task, key) for key in keys] for split, keys in split_keys().items()}}


@lru_cache(maxsize=1)
def _assignments():
    return {tuple(sorted(render(task, key).items())): split
            for split, keys in split_keys().items() for key in keys for task in ("instructions", "language")}


def check_partition(splits):
    """Verify declared provenance against the actual formatted inputs AND answers."""
    assignment = _assignments()
    for split, records in splits.items():
        for record in records:
            if assignment.get(tuple(sorted(record.items()))) != split:
                raise ValueError(f"Record violates the device-action partition or rendering in {split}")
