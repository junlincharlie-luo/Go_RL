"""Integration test: run 2 full iterations with small config."""

import sys
import os
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.orchestrator import Orchestrator


@pytest.fixture
def small_config(tmp_path):
    return {
        'board_size': 9,
        'komi': 7.5,
        'num_res_blocks': 2,
        'num_filters': 32,
        'num_input_channels': 17,
        'num_history': 8,
        'num_simulations': 10,
        'num_simulations_eval': 5,
        'c_puct': 1.5,
        'dirichlet_alpha': 0.15,
        'dirichlet_epsilon': 0.25,
        'temperature_threshold': 5,
        'games_per_iteration': 2,
        'max_game_length': 30,
        'replay_buffer_size': 1000,
        'augment_symmetry': True,
        'batch_size': 16,
        'training_steps_per_iter': 5,
        'learning_rate': 0.01,
        'lr_schedule': [],
        'momentum': 0.9,
        'weight_decay': 0.0001,
        'eval_games': 2,
        'eval_win_threshold': 0.55,
        'checkpoint_dir': str(tmp_path / 'checkpoints'),
        'log_dir': str(tmp_path / 'logs'),
    }


def test_full_pipeline_two_iterations(small_config):
    """Run 2 iterations and verify no crashes, checkpoints saved."""
    orchestrator = Orchestrator(small_config)
    orchestrator.run(num_iterations=2)

    # Check checkpoints exist
    ckpt_dir = small_config['checkpoint_dir']
    assert os.path.exists(os.path.join(ckpt_dir, 'checkpoint_0000.pt'))
    assert os.path.exists(os.path.join(ckpt_dir, 'checkpoint_0001.pt'))
    assert os.path.exists(os.path.join(ckpt_dir, 'best.pt'))

    # Check buffer has data
    assert len(orchestrator.buffer) > 0


def test_resume_from_checkpoint(small_config):
    """Run 1 iteration, save, resume."""
    orchestrator = Orchestrator(small_config)
    orchestrator.run(num_iterations=1)

    ckpt_path = os.path.join(small_config['checkpoint_dir'], 'best.pt')
    assert os.path.exists(ckpt_path)

    # Resume
    orchestrator2 = Orchestrator(small_config)
    orchestrator2.run(num_iterations=1, resume_path=ckpt_path)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
