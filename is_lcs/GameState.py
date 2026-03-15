from enum import Enum, auto
import random


class EndState(Enum):
    LOSE_INVALID = -1.5
    LOSE = -1
    DRAW = 0
    WIN_INVALID = 0.5
    WIN = 1
    ONGOING = auto()

class GameState:
    board: list
    # 3x3 List
    #  -1 = enemy spot
    #   0 = empty spot
    #   1 = player spot

    def __init__(self, board: list = None):
        if board is None:
            self.board = [
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0]
            ]
        else:
            self.board = board

    def check_for_end(self) -> EndState:
        # 3 in a row?
        win_tuple = (1,1,1)
        lose_tuple = (-1,-1,-1)
        for row in self.board:
            row_tuple = tuple(row)
            if row_tuple == win_tuple:
                return EndState.WIN
            elif row_tuple == lose_tuple:
                return EndState.LOSE
        for column_index in range(len(self.board)):
            column_tuple = (self.board[0][column_index], self.board[1][column_index], self.board[2][column_index])
            if column_tuple == win_tuple:
                return EndState.WIN
            elif column_tuple == lose_tuple:
                return EndState.LOSE
        diagonal_tuple1 = (self.board[0][0], self.board[1][1], self.board[2][2])
        diagonal_tuple2 = (self.board[0][2], self.board[1][1], self.board[2][0])
        if diagonal_tuple1 == win_tuple or diagonal_tuple2 == win_tuple:
            return EndState.WIN
        elif diagonal_tuple1 == lose_tuple or diagonal_tuple2 == lose_tuple:
            return EndState.LOSE

        # draw?
        for row in self.board:
            for space in row:
                if space == 0:
                    return EndState.ONGOING
        return EndState.DRAW
    
    def __repr__(self) -> str:
        char_table = {
            -1: 'O',
            0: ' ',
            1: 'X'
        }
        out_str = ""
        for row in self.board:
            for space in row:
                out_str += char_table[space] + "|"
            out_str = out_str[:-1] + "\n"
            out_str += "-"*5 + "\n"
        return out_str[:-6]
    
    def boardstate_to_encoding(self):
        encoding = ""
        for row in self.board:
            for space in row:
                if space == 1:
                    encoding += "X"
                elif space == -1:
                    encoding += "O"
                elif space == 0:
                    encoding += "_"
                else:
                    raise ValueError(f"invalid boardstate: {self.board}")
        return encoding    

    @staticmethod
    def encoding_to_boardstate(encoding: str):
        if len(encoding) != 9:
            raise ValueError(f"encoding \"{encoding}\" is not 9 char's")
        board = []
        for i,c in enumerate(encoding):
            if (i % 3 == 0): board.append([])
            if c == "O":
                board[i // 3].append(-1)
            elif c == "X":
                board[i // 3].append(1)
            else:
                board[i // 3].append(0)
        return board
    
    @staticmethod
    def random_board():
        new_board = []
        for _ in range(3):
            row = []
            for _ in range(3):
                r = random.random()
                if r < 0.33:
                    row.append(0)
                elif r < 0.66:
                    row.append(1)
                else:
                    row.append(-1)
            new_board.append(row)
        return new_board
    
    @staticmethod
    def random_winning_state() -> (str, int):
        winning_triplet = random.choice(TRIPLETS)
        solution = random.choice(winning_triplet)
        encoding = ["_"]*9
        for enemy_space in random.sample([i for i in range(9) if i not in winning_triplet], k=2):
            encoding[enemy_space] = "O"
        for i in winning_triplet:
            encoding[i] = "X"
        encoding[solution] = "_"
        encoding = "".join(encoding)
        return encoding, solution

    def random_move(self, player: int):
        empty_spaces = []
        for i in range(3):
            for j in range(3):
                if self.board[i][j] == 0:
                    empty_spaces.append((i,j))
        move = random.choice(empty_spaces)
        self.board[move[0]][move[1]] = player


    def change_board(self, move: int, player: int):
        row = move // 3
        column = move % 3
        if self.board[row][column] != 0:
            raise ValueError(f"move {move} is not empty")
        self.board[row][column] = player

TRIPLETS = [
    (0,1,2), (3,4,5), (6,7,8), #rows
    (0,3,6), (1,4,7), (2,5,8), #columns
    (0,4,8), (2,4,6)           #diagonals
]
