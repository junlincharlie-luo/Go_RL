"""Main orchestrator: self-play → train → evaluate loop."""

import os
import copy
import torch
import yaml
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from .nn.network import AlphaGoZeroNet
from .mcts.mcts import MCTS
from .selfplay.player import SelfPlayAgent
from .selfplay.replay_buffer import ReplayBuffer
from .training.trainer import Trainer
from .training.checkpoint import save_checkpoint, load_checkpoint
from .evaluation.evaluator import Evaluator


class Orchestrator:
    """Runs the full AlphaGo Zero training pipeline."""

    def __init__(self, config: dict):
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Create model
        self.best_model = AlphaGoZeroNet(
            board_size=config['board_size'],
            num_input_channels=config['num_input_channels'],
            num_filters=config['num_filters'],
            num_res_blocks=config['num_res_blocks'],
        ).to(self.device)

        # Replay buffer
        self.buffer = ReplayBuffer(
            max_size=config['replay_buffer_size'],
            augment=config.get('augment_symmetry', True),
            board_size=config['board_size'],
        )

        # Trainer
        self.trainer = Trainer(
            model=self.best_model,
            learning_rate=config['learning_rate'],
            momentum=config['momentum'],
            weight_decay=config['weight_decay'],
            lr_schedule=config.get('lr_schedule', []),
            device=self.device,
            log_dir=config.get('log_dir', 'logs'),
        )

        # Evaluator
        self.evaluator = Evaluator(
            num_games=config['eval_games'],
            num_simulations=config.get('num_simulations_eval', 200),
            c_puct=config['c_puct'],
            win_threshold=config['eval_win_threshold'],
            device=self.device,
        )

        # Directories
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.writer = SummaryWriter(config.get('log_dir', 'logs'))

    def run(self, num_iterations: int = None, resume_path: str = None):
        """Run the full training loop."""
        start_iter = 0
        if resume_path and os.path.exists(resume_path):
            start_iter, total_steps = load_checkpoint(
                resume_path, self.best_model, self.trainer.optimizer, self.device
            )
            self.trainer.total_steps = total_steps
            print(f"Resumed from iteration {start_iter}, step {total_steps}")

        n_iters = num_iterations or self.config.get('num_iterations', 500)

        for iteration in range(start_iter, start_iter + n_iters):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}")
            print(f"{'='*60}")

            # Phase 1: Self-play
            print(f"\nSelf-play: {self.config['games_per_iteration']} games...")
            self._run_selfplay(iteration)

            # Phase 2: Training
            if len(self.buffer) >= self.config['batch_size']:
                print(f"\nTraining: {self.config['training_steps_per_iter']} steps...")
                losses = self._run_training()
                print(f"  Policy loss: {losses['policy_loss']:.4f}")
                print(f"  Value loss:  {losses['value_loss']:.4f}")
                print(f"  Total loss:  {losses['total_loss']:.4f}")

                self.writer.add_scalar('iter/policy_loss', losses['policy_loss'], iteration)
                self.writer.add_scalar('iter/value_loss', losses['value_loss'], iteration)
            else:
                print(f"\nSkipping training: buffer has {len(self.buffer)} < {self.config['batch_size']} samples")

            # Phase 3: Evaluation
            print(f"\nEvaluation: {self.config['eval_games']} games...")
            self._run_evaluation(iteration)

            # Save checkpoint
            ckpt_path = os.path.join(self.checkpoint_dir, f'checkpoint_{iteration:04d}.pt')
            save_checkpoint(
                self.best_model, self.trainer.optimizer,
                iteration, self.trainer.total_steps, ckpt_path
            )
            # Also save as 'best.pt'
            best_path = os.path.join(self.checkpoint_dir, 'best.pt')
            save_checkpoint(
                self.best_model, self.trainer.optimizer,
                iteration, self.trainer.total_steps, best_path
            )
            print(f"Checkpoint saved: {ckpt_path}")

    def _run_selfplay(self, iteration: int):
        """Generate self-play games and add to buffer."""
        self.best_model.eval()
        mcts = MCTS(
            self.best_model,
            num_simulations=self.config['num_simulations'],
            c_puct=self.config['c_puct'],
            dirichlet_alpha=self.config['dirichlet_alpha'],
            dirichlet_epsilon=self.config['dirichlet_epsilon'],
            device=self.device,
        )
        agent = SelfPlayAgent(
            mcts,
            temperature_threshold=self.config['temperature_threshold'],
            max_game_length=self.config.get('max_game_length', 200),
        )

        total_moves = 0
        for game_idx in tqdm(range(self.config['games_per_iteration']), desc='Self-play'):
            record = agent.play_game()
            self.buffer.add_game(record)
            total_moves += record.num_moves

        avg_length = total_moves / self.config['games_per_iteration']
        print(f"  Avg game length: {avg_length:.1f}, Buffer size: {len(self.buffer)}")
        self.writer.add_scalar('selfplay/avg_game_length', avg_length, iteration)
        self.writer.add_scalar('selfplay/buffer_size', len(self.buffer), iteration)

    def _run_training(self) -> dict:
        """Train the model from replay buffer."""
        return self.trainer.train_steps(
            self.buffer,
            num_steps=self.config['training_steps_per_iter'],
            batch_size=self.config['batch_size'],
        )

    def _run_evaluation(self, iteration: int):
        """Evaluate candidate model against best."""
        # For simplicity in the main loop, we train the best model directly
        # and periodically evaluate against a snapshot
        # In a full implementation, you'd train a separate candidate
        candidate = copy.deepcopy(self.best_model)

        c_wins, b_wins, draws, win_rate = self.evaluator.evaluate(candidate, self.best_model)
        print(f"  Candidate wins: {c_wins}, Best wins: {b_wins}, Draws: {draws}")
        print(f"  Win rate: {win_rate:.2%}")

        self.writer.add_scalar('eval/candidate_win_rate', win_rate, iteration)
        self.writer.add_scalar('eval/candidate_wins', c_wins, iteration)
        self.writer.add_scalar('eval/best_wins', b_wins, iteration)
