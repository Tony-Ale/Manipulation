"""Success-only grasp replay and supervised updates, independent of PPO randomness."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch

from controller.grasp_network import Generator, rotation, scene_input
from controller.collisions import hand_obstacle_clearance
from environment.model import HAND_NAMES, native_position_bounds
from rl.observations import pose_features


def initial_label_clearance(scene):
    """An airborne grasp label must also fit at its recorded input's object pose."""
    initial_object = scene.pose('carton')
    clearance = hand_obstacle_clearance(scene)
    lower, upper = native_position_bounds(scene.model, HAND_NAMES)

    def measure(target):
        relative = np.eye(4)
        relative[:3, 3], relative[:3, :3] = target[:3], rotation(target[3:9])
        # Match the generator's native joint clipping, including every finger.
        return clearance(initial_object @ relative, np.clip(target[9:16], lower, upper))

    return measure


def opening_pose_valid(scene, pose, opening, table_margin):
    """Baseline-label rule only; never changes an executing policy's targets."""
    table = hand_obstacle_clearance(scene, [scene.model.geom('table').id])
    container = hand_obstacle_clearance(scene, [g for g in scene.obstacle_geoms
                                               if scene.model.geom(g).name.startswith('container_')])
    objects = hand_obstacle_clearance(scene, scene.object_geoms)
    return table(pose, opening) >= table_margin and container(pose, opening) >= 0. and objects(pose, opening) >= 0.


def opening_label_valid(scene, target, ik_settings, table_margin):
    """Check the recorded opening at both requested and native-IK-recovered poses."""
    import mujoco
    from controller.ik import InverseKinematics
    from controller.grasp_posture import private_scene
    relative = np.eye(4)
    relative[:3, 3], relative[:3, :3] = target[:3], rotation(target[3:9])
    desired = scene.pose('carton') @ relative
    low, high = native_position_bounds(scene.model, HAND_NAMES)
    touch, opening = [np.clip(v, low, high) for v in (target[9:16], target[16:23])]
    if not opening_pose_valid(scene, desired, opening, table_margin):
        return False
    seed = scene.data.qpos.copy()
    seed[scene.hand_q] = touch
    try:
        q, error = InverseKinematics(scene, ik_settings).fit(seed, desired)
    except RuntimeError:
        return False
    if not error['converged']:
        return False
    recovered = private_scene(scene, scene.data)
    recovered.data.qpos[:] = q
    recovered.data.qpos[scene.hand_q] = touch
    mujoco.mj_fwdPosition(scene.model, recovered.data)
    return opening_pose_valid(scene, recovered.pose('grasp'), opening, table_margin)


class GraspCapture:
    """Capture one airborne three-inner-pad grasp; retain only on task success.

    Acquisition readiness may be verified or scheduled. Contact measurements
    remain required, without adding a second settling timer during transport.
    """
    def __init__(self, inputs, opening, closing=None, *, predict_placement=False, label_clearance=None):
        self.inputs = inputs
        self.opening = np.asarray(opening).copy()
        self.closing = None if closing is None else np.asarray(closing).copy()
        self.example = None
        self.reason = 'not_acquired'
        self.predict_placement = predict_placement
        self.placement = None
        self.label_clearance = label_clearance
        self.initial_clearance = None

    def tick(self, *, fingers, pose, feedback, acquired, airborne, placed,
             before_closure=False):
        if self.example is not None:
            return
        if before_closure:
            self.opening = np.asarray(fingers).copy()
        if not acquired:
            self.reason = 'not_acquired'
        elif placed or not airborne:
            self.reason = 'not_airborne'
        elif not np.all(feedback['inner_load'] > 0.) or not feedback['pads_valid']:
            self.reason = 'finger_contact_or_pose'
        else:
            # Contact is measured; closure remains the geometric endpoint, not
            # an effort-mode servo target or the already-touching posture.
            closing = fingers if self.closing is None else self.closing
            target = np.r_[pose_features(pose), fingers, self.opening, closing].astype(np.float32)
            self.example = (*self.inputs, target)
            self.reason = 'captured'

    def outcome(self, success):
        if not success:
            return 'task_failed'
        if self.example is None:
            return self.reason
        if self.predict_placement and self.placement is None:
            return 'missing_placement'
        if self.label_clearance is not None:
            if self.initial_clearance is None:
                self.initial_clearance = self.label_clearance(self.example[2])
            if self.initial_clearance < 0.:
                return 'initial_pose_collision'
        return 'accepted'

    def complete(self, success):
        if self.outcome(success) != 'accepted':
            return None
        if self.predict_placement:
            return (*self.example[:2], np.r_[self.example[2], self.placement].astype(np.float32))
        return self.example


class GraspLearner:
    """Success-only replay and supervised fitting; variants stay with their scene."""
    def __init__(self, config, seed):
        self.config = deepcopy(config)
        self.seed = seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = Generator(config['model'])
            self.network.scale[:3] = .01
        self.network.eval()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config['learning_rate'])
        self.rng = np.random.default_rng(seed)
        self.buffer = []
        self.records = []
        self.fit_state = None
        self.refreshed = False
        self.samples = self.updates = self.epochs = 0
        self.phase = 'collection'
        self.baseline_attempts = self.baseline_successes = self.pretrain_epochs = 0
        self.online_blocks = 0
        self.pending_episodes = 0
        self.replay_revision = self.trained_revision = 0
        # A checkpoint can resume an unfinished epoch without repeating minibatches.
        self.order = None
        self.variants = None
        self.cursor = 0
        self.scaling_fitted = False
        self.scheduler = None

    def prepare_pretraining(self):
        """Fit output units once to baseline labels, never to PPO observations."""
        if self.scaling_fitted:
            return
        indices = range(len(self.buffer)) if self.fit_state is None else self.fit_state['train']
        targets = torch.from_numpy(np.stack([self.buffer[i][2] for i in indices]))
        self.network.mean.copy_(targets.mean(0))
        self.network.scale.copy_(targets.std(0, unbiased=len(targets) > 1).clamp_min(.01))
        with torch.no_grad():
            self.network.decoder[-1].bias.zero_()
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.config['pretrain_epochs'], eta_min=0.)
        self.scaling_fitted = True

    def finish_pretraining(self):
        """Keep the final weights and restore the online learning rate."""
        # Cosine pretraining ends near zero; online learning must remain enabled.
        for group in self.optimizer.param_groups:
            group['lr'] = self.config['learning_rate']
        self.scheduler = None
        self.trained_revision = self.replay_revision

    def episode_completed(self, example, success, *, record=None):
        self.pending_episodes += 1
        self.complete(example, success, record=record)

    def refresh_due(self, step):
        requested = self.config.get('refresh_step')
        return requested is not None and not self.refreshed and step >= requested

    def online_update(self, *, final=False):
        if self.config.get('refresh_step') is not None:
            if final or not self.refresh_due(getattr(self, 'training_step', 0)):
                return None
            fresh = GraspLearner(self.config, self.seed)
            fresh.buffer, fresh.records = list(self.buffer), deepcopy(self.records)
            for key in ('samples', 'baseline_successes', 'baseline_attempts', 'replay_revision'):
                setattr(fresh, key, getattr(self, key))
            loss = fresh.fit()
            fresh.finish_pretraining()
            fresh.phase, fresh.refreshed = 'ppo', True
            fresh.online_blocks = self.online_blocks + 1
            # Existing environments hold this network object, including the
            # partially completed physical episode at the refresh boundary.
            network = self.network
            network.load_state_dict(fresh.network.state_dict())
            self.__dict__.update(fresh.__dict__)
            self.network = network
            self.optimizer = torch.optim.Adam(network.parameters(), lr=self.config['learning_rate'])
            self.optimizer.load_state_dict(fresh.optimizer.state_dict())
            return loss
        interval = self.config['online_every_episodes']
        if not final and self.pending_episodes < interval:
            return None
        if self.replay_revision == self.trained_revision:
            if not final:
                self.pending_episodes %= interval
            return None
        loss = self.update()
        self.trained_revision = self.replay_revision
        self.online_blocks += 1
        # Coalesce elapsed intervals at this boundary. Consume the interval only
        # after a successful update; a skipped unchanged interval still elapses.
        self.pending_episodes = 0 if final else self.pending_episodes % interval
        return loss

    def complete(self, example, success, *, record=None):
        if not success or example is None:
            return
        values = tuple(np.asarray(v, dtype=np.float32).copy() for v in example)
        if len(values) == 3 and values[0].ndim == 2:
            values = (values[0][None], *values[1:])
        if (len(values) != 3 or values[0].ndim != 3 or values[0].shape[-1] != 6
                or min(values[0].shape[:2]) < 1
                or values[1].shape != (24,) or values[2].shape != (self.network.output_size,)):
            raise ValueError('Expected surface variants VxNx6, context24 and matching generator target')
        if any(not np.isfinite(v).all() for v in values):
            raise ValueError('Nonfinite successful grasp label')
        if self.order is not None:
            raise RuntimeError('Cannot add replay examples during a supervised epoch')
        if self.buffer and values[0].shape != self.buffer[0][0].shape:
            raise ValueError('Replay surface sample count changed')
        self.samples += 1
        capacity = self.config['buffer_capacity']
        if self.config.get('refresh_step') is not None and len(self.buffer) >= capacity:
            # Preserve every accepted label for the one scratch refresh/resume.
            self.config['buffer_capacity'] = capacity = 2 * capacity
        if len(self.buffer) < capacity:
            self.buffer.append(values)
            self.records.append(deepcopy(record))
            self.replay_revision += 1
        else:
            # Keep teacher coverage while reservoir-sampling the online portion.
            protected = (self.baseline_successes if self.config.get('preserve_baseline', False)
                         and self.phase == 'ppo' else 0)
            index = int(self.rng.integers(self.samples-protected))
            if index < capacity-protected:
                self.buffer[protected+index] = values
                self.records[protected+index] = deepcopy(record)
                self.replay_revision += 1

    @torch.no_grad()
    def holdout_loss(self):
        """Average surface variants per scene, then weight families equally."""
        families = {}
        for i in self.fit_state['holdout']:
            points, context, target = (torch.from_numpy(v) for v in self.buffer[i])
            losses = self.network.losses(points, context[None].expand(len(points), -1),
                                         target[None].expand(len(points), -1))
            families.setdefault(self.records[i]['family'], []).append(float(losses.mean()))
        return float(np.mean([np.mean(values) for values in families.values()]))

    def fit(self, *, checkpoint=None):
        """Scene-held-out early stopping; resume with the same split and best Adam state."""
        settings = self.config['early_stopping']
        if self.fit_state is None:
            if len(self.records) != len(self.buffer) or any(r is None for r in self.records):
                raise ValueError('Generator early stopping requires seed/family metadata for every label')
            rng, held = np.random.default_rng(self.seed), set()
            for family in sorted({r['family'] for r in self.records}):
                seeds = sorted({r['seed'] for r in self.records if r['family'] == family})
                if len(seeds) < 2:
                    raise ValueError(f'Need separate generator train/holdout scenes for {family}')
                held.update(int(s) for s in rng.permutation(seeds)[:max(1, round(len(seeds)/4))])
            self.fit_state = dict(train=[i for i, r in enumerate(self.records) if r['seed'] not in held],
                holdout=[i for i, r in enumerate(self.records) if r['seed'] in held],
                best_loss=None, best_epoch=0, stale=0, best=None, history=[], finished=False)
        state = self.fit_state
        if state['finished']:
            return state['best_loss']
        self.phase = 'pretraining'
        while self.epochs < self.config['pretrain_epochs']:
            count = min(settings['check_every'] - self.epochs % settings['check_every'],
                        self.config['pretrain_epochs'] - self.epochs)
            self.update(count)
            loss = self.holdout_loss()
            state['history'].append(dict(epoch=self.epochs, holdout_loss=loss))
            if state['best_loss'] is None or loss < state['best_loss']:
                state.update(best_loss=loss, best_epoch=self.epochs, stale=0)
                state['best'] = deepcopy(dict(network=self.network.state_dict(), optimizer=self.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict(), rng=self.rng.bit_generator.state,
                    epochs=self.epochs, pretrain_epochs=self.pretrain_epochs, updates=self.updates))
            else:
                state['stale'] += 1
            print(f"Grasp pretraining: epoch {self.epochs}, holdout {loss:.6f}, "
                  f"best {state['best_loss']:.6f} at {state['best_epoch']}", flush=True)
            if state['stale'] >= settings['patience'] or self.epochs == self.config['pretrain_epochs']:
                state['stopped_epoch'] = self.epochs
                best = state.pop('best')
                self.network.load_state_dict(best['network'])
                self.optimizer.load_state_dict(best['optimizer'])
                self.scheduler.load_state_dict(best['scheduler'])
                self.rng.bit_generator.state = best['rng']
                for key in ('epochs', 'pretrain_epochs', 'updates'):
                    setattr(self, key, best[key])
                state['finished'] = True
            if checkpoint is not None:
                checkpoint()
            if state['finished']:
                break
        return state['best_loss']

    def update(self, epochs=None, *, checkpoint=None):
        epochs = self.config['online_epochs'] if epochs is None else epochs
        if not self.buffer:
            return None
        if self.phase == 'pretraining':
            self.prepare_pretraining()
        loss_sum, batches = 0., 0
        self.network.train()
        try:
            for _ in range(epochs):
                if self.order is None:
                    indices = np.arange(len(self.buffer)) if self.fit_state is None else np.asarray(self.fit_state['train'])
                    self.order = indices[self.rng.permutation(len(indices))]
                    self.variants = self.rng.integers(len(self.buffer[0][0]), size=len(self.order))
                    self.cursor = 0
                while self.cursor < len(self.order):
                    stop = min(self.cursor+self.config['batch_size'], len(self.order))
                    indices = self.order[self.cursor:stop]
                    data = [torch.from_numpy(np.stack(v)) for v in
                            zip(*(self.buffer[int(i)] for i in indices))]
                    # Every example is visited once per epoch, with one of its
                    # surface samplings. Geometry and grasp labels stay unchanged.
                    variants = self.variants[self.cursor:stop]
                    data[0] = data[0][np.arange(len(indices)), variants]
                    loss = self.network(*data)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite grasp loss')
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    self.cursor = stop
                    self.updates += 1
                    loss_sum += float(loss.detach()); batches += 1
                self.order = None
                self.variants = None
                self.cursor = 0
                self.epochs += 1
                if self.phase == 'pretraining':
                    self.pretrain_epochs += 1
                    self.scheduler.step()
                if checkpoint is not None:
                    checkpoint()
        finally:
            self.network.eval()
        return loss_sum/batches if batches else None

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(config=self.config['model'], settings=self.config,
                    seed=self.seed, records=self.records, fit_state=self.fit_state, refreshed=self.refreshed,
                    placement_frame='wrist_in_container' if self.network.predict_placement else None,
                    state=self.network.state_dict(), optimizer=self.optimizer.state_dict(),
                    buffer=[tuple(torch.from_numpy(v) for v in sample) for sample in self.buffer],
                    rng=self.rng.bit_generator.state, samples=self.samples, updates=self.updates,
                    epochs=self.epochs, phase=self.phase, baseline_attempts=self.baseline_attempts,
                    baseline_successes=self.baseline_successes, pretrain_epochs=self.pretrain_epochs,
                    online_blocks=self.online_blocks, cursor=self.cursor,
                    pending_episodes=self.pending_episodes, replay_revision=self.replay_revision,
                    trained_revision=self.trained_revision,
                    scaling_fitted=self.scaling_fitted,
                    scheduler=None if self.scheduler is None else self.scheduler.state_dict(),
                    variants=None if self.variants is None else torch.from_numpy(self.variants),
                    order=None if self.order is None else torch.from_numpy(self.order))
        temporary = path.with_suffix(path.suffix+'.tmp')
        torch.save(data, temporary)
        temporary.replace(path)

    def load(self, path):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        expected, actual = deepcopy(self.config), deepcopy(saved['settings'])
        expected.pop('resume', None); actual.pop('resume', None)
        # Grasp source selects execution, not supervised architecture or optimizer.
        for settings in (expected, actual):
            settings.pop('source', None)
            settings['model'].setdefault('predict_placement', False)
        # A researcher may extend an exhausted collection budget on resume.
        expected.pop('baseline_max_episodes'); actual.pop('baseline_max_episodes')
        if expected.get('refresh_step') is not None and actual['buffer_capacity'] >= expected['buffer_capacity']:
            self.config['buffer_capacity'] = expected['buffer_capacity'] = actual['buffer_capacity']
        if expected != actual:
            raise ValueError('Resume requires the same grasp learning settings')
        self.network.load_state_dict(saved['state'])
        self.optimizer.load_state_dict(saved['optimizer'])
        self.buffer = [tuple(v.numpy().copy() for v in sample) for sample in saved['buffer']]
        self.seed = saved.get('seed', self.seed)
        self.records = saved.get('records', [None] * len(self.buffer))
        self.fit_state = saved.get('fit_state')
        self.refreshed = saved.get('refreshed', False)
        self.rng.bit_generator.state = saved['rng']
        for key in ('samples', 'updates', 'epochs', 'phase', 'baseline_attempts',
                    'baseline_successes', 'pretrain_epochs', 'online_blocks', 'cursor',
                    'pending_episodes', 'replay_revision', 'trained_revision'):
            setattr(self, key, saved[key])
        self.order = None if saved['order'] is None else saved['order'].numpy().copy()
        self.variants = None if saved['variants'] is None else saved['variants'].numpy().copy()
        self.scaling_fitted = saved['scaling_fitted']
        if saved['scheduler'] is not None:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config['pretrain_epochs'], eta_min=0.)
            self.scheduler.load_state_dict(saved['scheduler'])
        self.network.eval()
