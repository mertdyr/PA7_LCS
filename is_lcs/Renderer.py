import matplotlib.pyplot as plt
import numpy as np
import random
from matplotlib.animation import ArtistAnimation


def RenderSimulation(states):
    images = []
    fig, ax = plt.subplots()

    for x in range(1,3):
        ax.axhline(y=x, color='k', linewidth=2)
        ax.axvline(x=x, color='k', linewidth=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0,3)
    ax.set_ylim(0,3)
    ax.set_aspect('equal')
    positions = [(x, y) for y in range(2, -1, -1) for x in range(3)]
    
    
    for state in states:
        current_artists = []
        for i, symbol in enumerate(state.boardstate_to_encoding()):
            if symbol == 'X':
                x, y = positions[i]
                artist, = ax.plot(x + 0.5, y + 0.5, 'x', color='red', markersize=40, markeredgewidth=3)
                current_artists.append(artist)
            elif symbol == 'O':
                x, y = positions[i]
                artist = ax.add_artist(plt.Circle((x + 0.5, y + 0.5), 0.3, color='blue', fill=False, linewidth=3))
                current_artists.append(artist)

        images.append(current_artists)
    return ArtistAnimation(fig, images[1:], interval=500, blit=True, repeat_delay=1000)

