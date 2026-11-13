import numpy as np
import pytest
import torch
from rl.grasp_learning import GraspLearner, GraspCapture


def settings(**changes):
    return dict(model=dict(point_layers=[8], hidden=16, proposals=1),
        learning_rate=.001, batch_size=2, buffer_capacity=4, baseline_successes=2,
        baseline_max_episodes=4, pretrain_epochs=2, online_epochs=3, online_every_episodes=1, surface_resamples=1, resume=None, **changes)


def learner():
    torch.set_num_threads(1)
    return GraspLearner(settings(), 42)


def example(offset=0.):
    return np.zeros((8, 6), np.float32), np.zeros(24, np.float32), np.full(30, offset, np.float32)


def test_pretraining_only_evaluates_losses_for_optimizer_batches(monkeypatch):
    model = learner()
    for value in (.1,.2,.3):
        model.complete(example(value),True)
    model.phase = 'pretraining'
    calls = []
    original = model.network.losses
    def counted(*args,**kwargs):
        calls.append(torch.is_grad_enabled())
        return original(*args,**kwargs)
    monkeypatch.setattr(model.network,'losses',counted)
    model.update(2)
    assert calls == [True]*4
    assert model.updates == 4
    assert not hasattr(model,'best')


def test_success_only_replay_retains_data_and_visits_partial_minibatch():
    model = learner()
    model.complete(example(), False)
    assert model.samples == 0 and model.update() is None
    for value in (.1, .2, .3):
        model.complete(example(value), True)
    before = [p.detach().clone() for p in model.network.parameters()]
    seen = []
    model.network.register_forward_pre_hook(lambda module, args: seen.append(args[2][:, 0].tolist()))
    assert np.isfinite(model.update())
    assert model.updates == 6 and model.epochs == 3 and len(model.buffer) == 3
    for epoch in range(3):
        assert sorted(sum(seen[epoch*2:epoch*2+2], [])) == pytest.approx([.1, .2, .3])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.network.parameters()))


def test_reservoir_matches_algorithm_and_is_bounded():
    model = learner()
    rng = np.random.default_rng(42)
    expected = list(range(4))
    for i in range(100):
        model.complete(example(i), True)
        if i >= 4:
            j = int(rng.integers(i+1))
            if j < 4:
                expected[j] = i
    assert model.samples == 100 and len(model.buffer) == 4
    assert [int(v[2][0]) for v in model.buffer] == expected
    assert any(v < 96 for v in expected)  # It is not a FIFO of recent successes.


def test_rng_isolation_and_resume_replays_identically(tmp_path):
    torch.manual_seed(19); state = torch.get_rng_state().clone()
    model = learner()
    for i in range(7):
        model.complete(example(.01*i), True)
    model.update()
    assert torch.equal(state, torch.get_rng_state())
    path = tmp_path/'grasp_generator.pt'; model.save(path)
    restored = learner(); restored.load(path)
    for i in range(7, 20):
        model.complete(example(.01*i), True); restored.complete(example(.01*i), True)
    model.update(); restored.update()
    assert model.samples == restored.samples and model.updates == restored.updates
    for a, b in zip(model.buffer, restored.buffer):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    for a, b in zip(model.network.parameters(), restored.network.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert model.rng.bit_generator.state == restored.rng.bit_generator.state


def test_protected_baseline_and_online_reservoir_resume(tmp_path):
    model = GraspLearner(settings(preserve_baseline=True), 42)
    for i in range(2):
        model.complete(example(i), True)
    model.baseline_successes = 2
    model.phase = 'ppo'
    rng = np.random.default_rng(42)
    expected = [2, 3]
    for i in range(2, 50):
        model.complete(example(i), True)
        if i >= 4:
            index = int(rng.integers(i-1))
            if index < 2:
                expected[index] = i
    assert [int(v[2][0]) for v in model.buffer] == [0, 1, *expected]
    path = tmp_path/'protected.pt'
    model.save(path)
    restored = GraspLearner(settings(preserve_baseline=True), 42)
    restored.load(path)
    for i in range(50, 100):
        model.complete(example(i), True)
        restored.complete(example(i), True)
        index = int(rng.integers(i-1))
        if index < 2:
            expected[index] = i
    assert [int(v[2][0]) for v in model.buffer[:2]] == [0, 1]
    assert [int(v[2][0]) for v in model.buffer[2:]] == expected
    assert any(v > 3 for v in expected)
    model.update(); restored.update()
    for a, b in zip(model.network.parameters(), restored.network.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert model.rng.bit_generator.state == restored.rng.bit_generator.state


def test_measured_corrected_grasp_not_initial_proposal_or_effort():
    capture = GraspCapture(example()[:2], np.zeros(7))
    feedback = dict(inner_load=np.ones(3), pads_valid=True, load_support=1., relative_velocity=np.zeros(6))
    pose = np.eye(4); pose[:3, 3] = [.1, .2, .3]
    kwargs = dict(pose=pose, feedback=feedback, acquired=True, airborne=True, placed=False)
    capture.tick(fingers=np.full(7, .1), **kwargs)
    assert capture.complete(False) is None
    capture.tick(fingers=np.full(7, .2), **kwargs)
    capture.tick(fingers=np.full(7, .3), **{**kwargs, 'placed':True, 'airborne':False})
    assert capture.complete(False) is None
    target = capture.complete(True)[2]
    np.testing.assert_allclose(target[:3], pose[:3, 3])
    np.testing.assert_allclose(target[9:16], .1)
    np.testing.assert_allclose(target[16:23], 0.)
    np.testing.assert_allclose(target[23:], .1)


@pytest.mark.parametrize('clearance,accepted', [(-.001, False), (0., True), (.001, True)])
def test_initial_pose_label_check_is_deferred_cached_and_does_not_change_success(clearance, accepted):
    calls = []
    capture = GraspCapture(example()[:2], np.zeros(7),
        label_clearance=lambda target: calls.append(target.copy()) or clearance)
    feedback = dict(inner_load=np.ones(3), pads_valid=True)
    capture.tick(fingers=np.zeros(7), pose=np.eye(4), feedback=feedback,
                 acquired=True, airborne=True, placed=False)
    assert not calls
    assert capture.complete(False) is None and not calls
    assert capture.outcome(True) == ('accepted' if accepted else 'initial_pose_collision')
    assert (capture.complete(True) is not None) == accepted
    assert len(calls) == 1  # Once per successful episode, never at controller rate.


@pytest.mark.parametrize('defect', ['contact', 'pose', 'load'])
def test_later_contact_change_does_not_erase_successful_verified_grasp(defect):
    capture = GraspCapture(example()[:2], np.zeros(7))
    feedback = dict(inner_load=np.ones(3), pads_valid=True, load_support=1., relative_velocity=np.zeros(6))
    kwargs = dict(fingers=np.ones(7), pose=np.eye(4), feedback=feedback, acquired=True,
                  airborne=True, placed=False)
    capture.tick(**kwargs)
    assert capture.example is not None
    if defect == 'contact': feedback['inner_load'][0] = 0
    if defect == 'pose': feedback['pads_valid'] = False
    if defect == 'load': feedback['load_support'] = .5
    capture.tick(**kwargs)
    capture.tick(**{**kwargs, 'placed':True, 'airborne':False})
    assert capture.complete(True) is not None
    assert capture.complete(False) is None


def test_moving_posture_cannot_replace_a_settled_grasp():
    capture = GraspCapture(example()[:2], np.zeros(7))
    feedback = dict(inner_load=np.ones(3), pads_valid=True, load_support=1., relative_velocity=np.zeros(6))
    kwargs = dict(fingers=np.ones(7), pose=np.eye(4), feedback=feedback, acquired=True,
                  airborne=True, placed=False)
    capture.tick(**kwargs)
    target = capture.example[2].copy()
    feedback['relative_velocity'][3] = .1
    capture.tick(**{**kwargs, 'fingers':np.full(7, .5)})
    np.testing.assert_array_equal(capture.example[2], target)
    capture.tick(**{**kwargs, 'placed':True, 'airborne':False})
    assert capture.complete(True) is not None


def test_reject_nonfinite_and_incompatible_replay():
    model = learner()
    with pytest.raises(ValueError, match='Nonfinite'):
        model.complete(example(np.nan), True)
    model.complete(example(), True)
    with pytest.raises(ValueError, match='sample count'):
        model.complete((np.zeros((4,6)), *example()[1:]), True)


def test_verified_moving_hold_reaches_online_replay_without_placement_speed_gate():
    capture = GraspCapture(example()[:2], np.zeros(7))
    feedback = dict(inner_load=np.ones(3), pads_valid=True,
                    relative_velocity=np.ones(6), load_support=1.)
    capture.tick(fingers=np.ones(7), pose=np.eye(4), feedback=feedback,
                 acquired=True, airborne=True, placed=False)
    model = learner()
    for _ in range(19):
        model.episode_completed(None, False)
    model.episode_completed(capture.complete(True), True)
    assert model.samples == 1
    assert capture.outcome(True) == 'accepted'
    assert np.isfinite(model.online_update())
    assert model.online_blocks == 1


@pytest.mark.parametrize('acquired,airborne,pads,reason', [
    (False, True, True, 'not_acquired'),
    (True, False, True, 'not_airborne'),
    (True, True, False, 'finger_contact_or_pose'),
])
def test_capture_reports_why_success_has_no_label(acquired, airborne, pads, reason):
    capture = GraspCapture(example()[:2], np.zeros(7))
    capture.tick(fingers=np.ones(7), pose=np.eye(4),
                 feedback=dict(inner_load=np.ones(3), pads_valid=pads),
                 acquired=acquired, airborne=airborne, placed=False)
    assert capture.complete(True) is None
    assert capture.outcome(True) == reason
    assert capture.outcome(False) == 'task_failed'


def test_measured_contact_does_not_erase_geometric_closure_endpoint():
    capture = GraspCapture(example()[:2], np.zeros(7), closing=np.full(7,.7))
    capture.tick(fingers=np.full(7,.2), pose=np.eye(4),
                 feedback=dict(inner_load=np.ones(3),pads_valid=True),
                 acquired=True,airborne=True,placed=False)
    target = capture.complete(True)[2]
    np.testing.assert_allclose(target[9:16], .2)
    np.testing.assert_allclose(target[23:30], .7)


def test_partial_supervised_epoch_resume_does_not_repeat_minibatches(tmp_path):
    config = settings(); config['batch_size'] = 1
    reference = GraspLearner(config, 42)
    interrupted = GraspLearner(config, 42)
    for value in (.1, .2, .3):
        reference.complete(example(value), True); interrupted.complete(example(value), True)
    reference.update(1)
    calls = []
    def interrupt(module, args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('Interrupted minibatch')
    hook = interrupted.network.register_forward_pre_hook(interrupt)
    with pytest.raises(RuntimeError, match='Interrupted minibatch'):
        interrupted.update(1)
    hook.remove()
    assert interrupted.cursor == 2 and interrupted.updates == 2
    interrupted.save(tmp_path/'partial.pt')
    restored = GraspLearner(config, 42); restored.load(tmp_path/'partial.pt')
    restored.update(1)
    assert restored.updates == 3 and restored.epochs == 1
    for a,b in zip(reference.network.parameters(), restored.network.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_opening_is_frozen_before_closure_not_before_first_load():
    capture = GraspCapture(example()[:2], np.zeros(7))
    f = dict(inner_load=np.zeros(3), pads_valid=False, load_support=0., relative_velocity=np.zeros(6))
    kw = dict(pose=np.eye(4), feedback=f, acquired=False, airborne=False, placed=False)
    capture.tick(fingers=np.full(7,.8),before_closure=True,**kw)
    capture.tick(fingers=np.full(7,.1),before_closure=False,**kw)
    np.testing.assert_array_equal(capture.opening,np.full(7,.8))


def test_surface_variants_share_label_and_are_sampled_without_changing_replay():
    model=learner()
    surfaces=np.stack([np.full((8,6),i,np.float32) for i in range(8)])
    model.complete((surfaces,*example(.1)[1:]),True)
    seen=[]
    model.network.register_forward_pre_hook(lambda module,args:seen.extend(args[0][:,0,0].tolist()))
    model.update(16)
    assert len(set(seen))>1
    np.testing.assert_array_equal(model.buffer[0][0],surfaces)
    np.testing.assert_array_equal(model.buffer[0][2],example(.1)[2])


def test_target_scaling_scheduler_final_weights_and_online_lr(tmp_path):
    model=learner()
    for value in (.1,.3):model.complete(example(value),True)
    model.phase='pretraining'
    model.update(1)
    torch.testing.assert_close(model.network.mean,torch.full((30,),.2))
    torch.testing.assert_close(model.network.scale,torch.full((30,),np.sqrt(.02)))
    assert model.optimizer.param_groups[0]['lr']==pytest.approx(.0005)
    path=tmp_path/'pretrain.pt';model.save(path)
    restored=learner();restored.load(path)
    restored.update(1);model.update(1)
    assert model.pretrain_epochs==restored.pretrain_epochs==2
    for a,b in zip(model.network.parameters(),restored.network.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    final={k:v.clone() for k,v in model.network.state_dict().items()}
    model.finish_pretraining()
    assert model.optimizer.param_groups[0]['lr']==.001
    for k,v in model.network.state_dict().items():torch.testing.assert_close(v,final[k],rtol=0,atol=0)
    mean,scale=model.network.mean.clone(),model.network.scale.clone()
    model.phase='ppo';model.complete(example(5.),True);model.update(1)
    torch.testing.assert_close(mean,model.network.mean,rtol=0,atol=0)
    torch.testing.assert_close(scale,model.network.scale,rtol=0,atol=0)
