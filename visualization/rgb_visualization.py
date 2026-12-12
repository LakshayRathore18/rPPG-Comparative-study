"""Show all 24 cached temporal channels in eight labeled panels."""
import matplotlib.pyplot as plt

from visualization.comparison_visualization import save


def rgb_figure(path, title, time, rgb):
    fig, axes = plt.subplots(8, 3, sharex=True, figsize=(12, 12), layout="constrained")
    fig.suptitle(title)
    for channel, (name, color) in enumerate(zip(("Red", "Green", "Blue"), ("#c5353a", "#19825b", "#2c66ae"), strict=True)):
        axes[0, channel].set_title(name)
        for group in range(8):
            ax = axes[group, channel]
            ax.plot(time, rgb[:, group, channel], c=color, lw=.75)
            ax.grid(alpha=.17)
            if channel == 0:
                ax.set_ylabel(f"Group {group}", fontsize=8)
    fig.supxlabel("Decoder seconds")
    fig.supylabel("Mean colour intensity")
    return save(fig, path)
