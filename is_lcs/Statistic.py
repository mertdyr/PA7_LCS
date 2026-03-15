from .GameState import EndState
import matplotlib.pyplot as plt
import numpy as np


class Statistic:
    mapping = {
        EndState.WIN: (0, "win"),
        EndState.DRAW: (1, "draw"),
        EndState.LOSE: (2, "lose"),
        EndState.WIN_INVALID: (3, "win invalid"),
        EndState.LOSE_INVALID: (4, "lose invalid")
    }

    def __init__(self):
        self.one_hot_timeline = np.empty((0, 5))

    def add_result(self, result):
        self.one_hot_timeline = np.vstack([self.one_hot_timeline, np.zeros((1, 5))])
        self.one_hot_timeline[-1, self.mapping[result][0]] = 1

    def __repr__(self):
        sums = np.sum(self.one_hot_timeline, axis=0, dtype=int)
        return f"Results: WIN: {sums[0] + sums[3]} ({sums[3]}), "\
               f"LOSE: {sums[2] + sums[4]} ({sums[4]}), "\
               f"DRAW: {sums[1]}"

    def win_rate(self):
        data = self.one_hot_timeline[:, [0, 3]]
        win_rate = np.sum(data) / len(self.one_hot_timeline)
        return win_rate

    def render(self, detail_level=20):
        fig = plt.figure()
        ax = fig.gca()
        n = self.one_hot_timeline.shape[0]
        window_size = n // (2 * detail_level) * 2 + 1
        filtered = np.empty((n-window_size//2*2, 5))
        for i in range(filtered.shape[1]):
            filtered[:, i] = np.convolve(self.one_hot_timeline[:, i], np.ones(window_size)/window_size, "valid")
        ax.plot(np.arange(window_size//2, n-window_size//2, dtype=int), filtered)
        ax.legend(list(map(lambda x: x[1], self.mapping.values())))
        ax.set_ylim(-0.1, 1.1)
        ax.grid()
        plt.show()
