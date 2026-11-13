"""A one-to-many grasp label must not force an average between valid modes."""
import numpy as np
import torch

from rl.grasp_learning import GraspLearner


def test_inference_emits_top_confidence_mode_without_geometry_selection():
    from controller.grasp_network import Generator
    model=Generator(dict(point_layers=[8],hidden=16,proposals=2))
    with torch.no_grad():
        model.decoder[-1].weight.zero_()
        model.decoder[-1].bias.zero_()
        model.decoder[-1].bias[0]=-1.
        model.decoder[-1].bias[30]=1.
        model.mode_probabilities.weight.zero_()
        model.mode_probabilities.bias.copy_(torch.tensor([-1.,1.]))
    value=model.generate(np.zeros((8,6),np.float32),np.zeros(24,np.float32),1)
    assert value.shape==(1,30)
    assert value[0,0]==1.


def test_ambiguous_targets_generate_one_learned_mode_instead_of_the_average():
    torch.set_num_threads(1)
    config = dict(model=dict(point_layers=[8],hidden=16,proposals=2),
        learning_rate=.01,batch_size=4,buffer_capacity=4,baseline_successes=4,
        baseline_max_episodes=4,pretrain_epochs=300,online_epochs=1,
        online_every_episodes=1,surface_resamples=1,resume=None)
    learner = GraspLearner(config,42)
    points, context = np.zeros((8,6),np.float32), np.zeros(24,np.float32)
    for sign in [-1.,1.,-1.,1.]:
        target = np.zeros(30,np.float32)
        target[0] = sign
        learner.complete((points,context,target),True)
    learner.phase = 'pretraining'
    learner.update(300)
    learner.finish_pretraining()
    values = learner.network.generate(points,context,1)
    assert values.shape == (1,30)
    assert abs(values[0,0]) > .9


def test_config_allows_multiple_internal_modes_but_emission_is_single():
    from rl.config import load_config, validate_config
    config=load_config()
    config['grasp_generator']['model']['proposals']=4
    validate_config(config)


def test_mode_probabilities_survive_generator_checkpoint_reload(tmp_path):
    config = dict(model=dict(point_layers=[8],hidden=16,proposals=2),
        learning_rate=.01,batch_size=2,buffer_capacity=4,baseline_successes=2,
        baseline_max_episodes=4,pretrain_epochs=2,online_epochs=1,
        online_every_episodes=1,surface_resamples=1,resume=None)
    learner=GraspLearner(config,42)
    points,context=np.zeros((8,6),np.float32),np.zeros(24,np.float32)
    learner.complete((points,context,np.ones(30,np.float32)),True)
    learner.update(2)
    expected=learner.network.generate(points,context,1)
    path=tmp_path/'generator.pt';learner.save(path)
    restored=GraspLearner(config,42);restored.load(path)
    np.testing.assert_array_equal(restored.network.generate(points,context,1),expected)
