"""Resolve a run directory or explicit PPO checkpoint."""

import json
from pathlib import Path


def policy_checkpoint(path):
    """Use an explicit completed checkpoint or the newest completed one in a run."""
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f'resume must point to a run or checkpoint folder: {path}')

    def completed(folder):
        marker = folder / 'manifest.json'
        if marker.is_file():
            try:
                record = json.loads(marker.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                return None  # A checkpoint write may have been interrupted.
            if record.get('status') == 'complete' and all((folder / name).is_file()
                    for name in ('policy.zip', 'normalization.pkl', 'training_state.pt')):
                step = record.get('actual_timesteps')
                return step if isinstance(step, int) and step >= 0 else None
        return None

    if (path / 'policy.zip').is_file() or path.parent.name == 'checkpoints':
        if completed(path) is None:
            raise ValueError(f'Incomplete PPO checkpoint: {path}')
        return path
    checkpoints = path / 'checkpoints'
    if checkpoints.is_dir():
        candidates = [(step, folder) for folder in checkpoints.iterdir()
                      if (step := completed(folder)) is not None]
        if candidates:
            checkpoint = max(candidates)[1]
            return checkpoint
    # A continuation interrupted before its first save still has its parent policy.
    marker = path / 'manifest.json'
    parent = json.loads(marker.read_text(encoding='utf-8')).get('parent_checkpoint') if marker.is_file() else None
    if parent:
        parent = (path / parent).resolve()
        if completed(parent) is None:
            raise ValueError(f'Missing or incomplete parent PPO checkpoint: {parent}')
        return parent
    raise ValueError(f'No completed PPO checkpoint in {path}')
