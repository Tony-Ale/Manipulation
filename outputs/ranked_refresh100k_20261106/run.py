"""Fresh PPO; ranked neural plans, append-only labels, one scratch generator refresh."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import torch

from rl.callbacks import TrainingCallback, isolated_randomness, save_policy_bundle
from rl.grasp_learning import GraspLearner
from outputs.clean88_fresh100k_20261105 import run as shared
from outputs.lr1e4_epochs2_100k_20261105 import study

ROOT = Path(__file__).resolve().parent
RUN = Path('runs') / ROOT.name
SOURCE = ROOT.parent / 'balanced128_fresh100k_20261105'
SWITCH = 50176


def prepare(arm='corrected'):
    ROOT.mkdir(exist_ok=True)
    bootstrap = ROOT / 'bootstrap'
    bootstrap.mkdir(exist_ok=True)
    settings = json.loads((SOURCE / 'settings.json').read_text())
    config = settings['rl']
    config['experiment'].update(name=ROOT.name, run_id=ROOT.name)
    config['grasp_generator'].update(buffer_capacity=500,
        resume=str(bootstrap / 'grasp_generator.pt'))
    config['test'].update(policy=str(RUN / 'checkpoints/step_000100000'),
                          output=str(ROOT / 'test100'))
    destination = bootstrap / 'grasp_generator.pt'
    if not destination.exists():
        state = torch.load(SOURCE / 'pretrained_generator.pt', weights_only=True)
        state['settings'] = deepcopy(config['grasp_generator'])
        torch.save(state, destination)
    saved = torch.load(destination, weights_only=True)
    assert len(saved['buffer']) == 128 and saved['settings'] == config['grasp_generator']
    original = torch.load(SOURCE / 'pretrained_generator.pt', weights_only=True)
    assert all(torch.equal(v, original['state'][k]) for k, v in saved['state'].items())
    copyfile(shared.REFERENCE / 'corrected/bootstrap/force_teacher.pt', bootstrap / 'force_teacher.pt')
    for name in ('cases.json', 'force_data.json'):
        copyfile(SOURCE / name, ROOT / name)
    path = ROOT / 'settings.json'
    if path.exists():
        assert json.loads(path.read_text()) == settings
    path.write_text(json.dumps(settings, indent=2))
    from rl.config import validate_config
    validate_config(config)
    assert not settings['controller']['planning_checks']
    assert not settings['controller']['acquisition']['verification']
    assert not settings['controller']['analytical_placement_search']
    assert config['ppo']['learning_rate'] == 1e-4 and config['ppo']['n_epochs'] == 2
    (ROOT / 'protocol.json').write_text(json.dumps(dict(
        fresh_ppo=True, seed=42, requested_steps=100000, whole_rollout_steps=100352,
        initial_generator_examples=128, modes=4, analytical_fallback=False,
        buffer_capacity=500, replacement=False, overflow='grow without discarding',
        labels='Existing successful airborne three-inner-pad capture and placement label',
        generator_refresh_step=SWITCH, generator_refresh_epochs=3000,
        generator_refresh='Fresh weights, target scaling, Adam and private shuffle RNG',
        ppo_at_refresh='Same live policy, optimizer, scene stream and physical episode',
        planning_checks=False, acquisition_verification=False,
        corrected_approach=True, analytical_placement_search=False,
        evaluations='Final only, same canonical100 scenes; exact100k snapshot',
        production_changes=False), indent=2))
    return settings


class RefreshLearner(GraspLearner):
    refreshed = False

    def fit_refresh(self, fresh):
        for _ in range(30):
            loss = fresh.update(100)
            (ROOT / 'refresh_status.json').write_text(json.dumps(dict(status='training',
                step=self.model.num_timesteps, examples=len(fresh.buffer), epochs=fresh.epochs)))
            print(f'Generator refresh: {fresh.epochs}/3000 epochs, {len(fresh.buffer)} examples', flush=True)
        return loss

    def complete(self, example, success):
        # GraspLearner's ordinary capture validation remains unchanged. Expand
        # only when necessary, before its reservoir replacement can run.
        if success and example is not None and len(self.buffer) >= self.config['buffer_capacity']:
            self.config['buffer_capacity'] = max(500, 2 * self.config['buffer_capacity'])
        return super().complete(example, success)

    def online_update(self, *, final=False):
        if self.refreshed or final or self.model.num_timesteps < SWITCH:
            return None
        model = self.model
        assert model.num_timesteps == SWITCH
        with isolated_randomness():
            save_policy_bundle(model, model.get_env(), RUN / 'checkpoints/before_generator_refresh', 'before_generator_refresh')
            self.save(ROOT / 'buffer_at_refresh.pt')
            fresh = GraspLearner(self.config, 42)
            fresh.buffer = list(self.buffer)
            for key in ('samples', 'baseline_successes', 'baseline_attempts', 'replay_revision'):
                setattr(fresh, key, getattr(self, key))
            fresh.phase = 'pretraining'
            (ROOT / 'refresh_status.json').write_text(json.dumps(dict(status='training',
                step=model.num_timesteps, examples=len(fresh.buffer), epochs=0)))
            loss = self.fit_refresh(fresh)
            fresh.finish_pretraining()
            fresh.phase = 'ppo'
            # Keep network identity: the existing environment holds this object.
            network = self.network
            network.load_state_dict(fresh.network.state_dict())
            self.__dict__.update(fresh.__dict__)
            self.network = network
            # Generator remains frozen after this block; retain a correctly
            # paired optimizer should the saved generator be trained later.
            self.optimizer = torch.optim.Adam(network.parameters(), lr=self.config['learning_rate'])
            self.optimizer.load_state_dict(fresh.optimizer.state_dict())
            self.model, self.refreshed = model, True
            self.online_blocks = 1
            self.save(ROOT / 'refreshed_generator.pt')
            save_policy_bundle(model, model.get_env(), RUN / 'checkpoints/after_generator_refresh', 'after_generator_refresh')
            (ROOT / 'refresh_status.json').write_text(json.dumps(dict(status='complete',
                step=model.num_timesteps, examples=len(self.buffer), epochs=self.epochs)))
        return loss


def train():
    from controller.grasp_network import Generator
    from outputs.acquisition_units_fresh_20261103 import run as runner
    prepare()
    original_env = runner.TrainingEnv
    original_generate, original_start, original_train = Generator.generate, TrainingCallback._on_training_start, runner.train

    class CollectingEnv(original_env):
        def __init__(self, *args, **kwargs):
            kwargs['collect_grasps'] = True
            super().__init__(*args, **kwargs)

    def start(callback):
        original_start(callback)
        callback.model.grasp_learner.model = callback.model

    def run_training(**kwargs):
        kwargs['extra_provenance'].update(generator_frozen=False,
            generator_refresh_step=SWITCH, generator_online_updates='One scratch refresh only',
            successful_label_collection=True, ranked_neural_modes=4)
        return original_train(**kwargs)

    locations = lambda arm: (ROOT, RUN) if arm == 'corrected' else (shared.REFERENCE / 'control', Path('runs/lr1e4_epochs2_control100k_20261105'))
    with patch.object(study, 'ROOT', ROOT), patch.object(study, 'locations', locations), \
         patch.object(study, 'prepare', prepare), patch.object(runner, 'FrozenGenerator', RefreshLearner), \
         patch.object(runner, 'TrainingEnv', CollectingEnv), patch.object(runner, 'train', run_training), \
         patch.object(TrainingCallback, '_on_training_start', start), \
         patch.object(Generator, 'generate', lambda self, p, c, n: original_generate(self, p, c, self.proposals)):
        study.train('corrected')
    final = RUN / 'checkpoints/final_step_000100352/grasp_generator.pt'
    copyfile(final, ROOT / 'buffer_final100k.pt')
    state = torch.load(final, weights_only=True)
    assert len(state['buffer']) == state['samples'] and state['online_blocks'] == 1
    (ROOT / 'buffer_summary.json').write_text(json.dumps(dict(
        examples=len(state['buffer']), initial_examples=128,
        accepted_ppo_examples=len(state['buffer']) - 128,
        includes_whole_rollout_tail_through=100352, replacement=False), indent=2))


def evaluate():
    from controller.grasp_network import Generator
    from outputs.learning_decline_20261105.approach import SafeApproachEnv
    from outputs.mug_clean_fresh_20261103 import snapshot_eval
    torch.set_num_threads(1)
    checkpoint = RUN / 'checkpoints/step_000100000'
    state = torch.load(checkpoint / 'grasp_generator.pt', weights_only=True)
    network = Generator(state['config']).eval()
    network.load_state_dict(state['state'])
    with patch.object(snapshot_eval, 'ResidualEnv', SafeApproachEnv):
        snapshot_eval.evaluate(RUN, json.loads((ROOT / 'cases.json').read_text()),
            ROOT / 'test100', ROOT.name, network, checkpoint=checkpoint)


def main(stage):
    torch.set_num_threads(1)
    if stage == 'all':
        with patch.object(shared, 'ROOT', ROOT):
            shared.all_stages(stages=('prepare', 'train', 'evaluate'), module=__spec__.name)
    else:
        {'prepare': prepare, 'train': train, 'evaluate': evaluate}[stage]()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('all', 'prepare', 'train', 'evaluate'))
    main(parser.parse_args().stage)
