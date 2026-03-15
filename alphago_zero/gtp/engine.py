"""GTP (Go Text Protocol) v2 engine for interactive play."""

import sys
from ..go.game import GameState
from ..go.board import BLACK, WHITE, PASS_MOVE
from ..mcts.mcts import MCTS
from ..nn.network import AlphaGoZeroNet


class GTPEngine:
    """GTP v2 engine compatible with Sabaki, GoGui, etc."""

    COLUMNS = 'ABCDEFGHJKLMNOPQRSTUVWXYZ'  # no 'I' in Go notation

    def __init__(self, network: AlphaGoZeroNet, num_simulations: int = 400,
                 c_puct: float = 1.5, device: str = 'cpu'):
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device
        self.board_size = 9
        self.komi = 7.5
        self.state = GameState(size=self.board_size)
        self.mcts = MCTS(network, num_simulations, c_puct, device=device)

        self._commands = {
            'protocol_version': self._cmd_protocol_version,
            'name': self._cmd_name,
            'version': self._cmd_version,
            'known_command': self._cmd_known_command,
            'list_commands': self._cmd_list_commands,
            'boardsize': self._cmd_boardsize,
            'clear_board': self._cmd_clear_board,
            'komi': self._cmd_komi,
            'play': self._cmd_play,
            'genmove': self._cmd_genmove,
            'quit': self._cmd_quit,
            'showboard': self._cmd_showboard,
        }

    def run(self, input_stream=None, output_stream=None):
        """Main GTP loop, reads from stdin, writes to stdout."""
        inp = input_stream or sys.stdin
        out = output_stream or sys.stdout

        while True:
            try:
                line = inp.readline()
                if not line:
                    break
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                # Check for optional command ID
                cmd_id = None
                if parts[0].isdigit():
                    cmd_id = parts[0]
                    parts = parts[1:]

                if not parts:
                    continue

                cmd_name = parts[0].lower()
                args = parts[1:]

                if cmd_name in self._commands:
                    try:
                        result = self._commands[cmd_name](args)
                        response = f"={'%s ' % cmd_id if cmd_id else ''}{result}\n\n"
                    except Exception as e:
                        response = f"?{'%s ' % cmd_id if cmd_id else ''}{str(e)}\n\n"
                else:
                    response = f"?{'%s ' % cmd_id if cmd_id else ''}unknown command\n\n"

                out.write(response)
                out.flush()

                if cmd_name == 'quit':
                    break

            except EOFError:
                break

    def _coord_to_action(self, coord_str: str) -> int:
        """Convert GTP coordinate (e.g. 'D4') to action index."""
        if coord_str.upper() == 'PASS':
            return self.board_size * self.board_size  # pass action

        col_char = coord_str[0].upper()
        row = int(coord_str[1:]) - 1

        col = self.COLUMNS.index(col_char)
        return row * self.board_size + col

    def _action_to_coord(self, action: int) -> str:
        """Convert action index to GTP coordinate."""
        n = self.board_size * self.board_size
        if action == n:
            return 'pass'
        row, col = divmod(action, self.board_size)
        return f'{self.COLUMNS[col]}{row + 1}'

    def _color_from_str(self, s: str) -> int:
        s = s.lower()
        if s in ('b', 'black'):
            return BLACK
        elif s in ('w', 'white'):
            return WHITE
        raise ValueError(f"Invalid color: {s}")

    def _cmd_protocol_version(self, args):
        return '2'

    def _cmd_name(self, args):
        return 'AlphaGoZero9x9'

    def _cmd_version(self, args):
        return '1.0'

    def _cmd_known_command(self, args):
        if args and args[0].lower() in self._commands:
            return 'true'
        return 'false'

    def _cmd_list_commands(self, args):
        return '\n'.join(sorted(self._commands.keys()))

    def _cmd_boardsize(self, args):
        size = int(args[0])
        if size != 9:
            raise ValueError("only board size 9 is supported")
        self.board_size = size
        self.state = GameState(size=size)
        return ''

    def _cmd_clear_board(self, args):
        self.state = GameState(size=self.board_size)
        return ''

    def _cmd_komi(self, args):
        self.komi = float(args[0])
        return ''

    def _cmd_play(self, args):
        color = self._color_from_str(args[0])
        action = self._coord_to_action(args[1])

        # If it's not our turn, we need to handle it
        # GTP allows playing moves for either color at any time
        if self.state.current_player != color:
            # Pass for the other player first
            n = self.board_size * self.board_size
            self.state = self.state.play(n)

        self.state = self.state.play(action)
        return ''

    def _cmd_genmove(self, args):
        color = self._color_from_str(args[0])

        # Ensure it's the right player's turn
        if self.state.current_player != color:
            n = self.board_size * self.board_size
            self.state = self.state.play(n)

        self.network.eval()
        action, _ = self.mcts.get_action_probs(
            self.state, temperature=0, add_noise=False
        )

        self.state = self.state.play(action)
        return self._action_to_coord(action)

    def _cmd_quit(self, args):
        return ''

    def _cmd_showboard(self, args):
        return '\n' + str(self.state.board)
