"""Regenerate the eight report figures from the project data and saved results.

Run with the project's Python environment. This script does not train models.
The original column names in the data files are preserved.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.path import Path as Polygon
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE.parent / "data", HERE.parent / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
blue, teal, rust, ink = "#356699", "#087f76", "#c7542d", "#18364c"
palette = [blue, "#efba59", rust]
models = {"KNN": "kNN", "SVM": "SVM", "Forêt": "Random forest",
          "AdaBoost": "AdaBoost", "Vote dur": "Hard voting", "Vote souple": "Soft voting"}
classes = ["Cold", "Moderate", "Hot"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": ink,
    "axes.labelcolor": ink, "axes.edgecolor": "#a6b8c0", "text.color": ink,
    "axes.titlesize": 13, "axes.titlepad": 8, "legend.frameon": False})


def table(number):
    name, = RESULTS.glob(f"{number:02d}_*.csv*")
    return pd.read_csv(name)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def blocks(x):
    h, w = x.shape[-2:]
    x = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, h % 2), (0, w % 2)])
    return x.reshape(*x.shape[:-2], (h + 1)//2, 2, (w + 1)//2, 2).sum(axis=(-3, -1))


def control_plot():
    # Monthly spatial medians must be computed before imputation.
    nc, = DATA.glob("*.nc")
    with Dataset(nc) as ds:
        ds.set_auto_mask(False)
        time = ds["valid_time"]
        dates = pd.DatetimeIndex(num2date(time[:], time.units, only_use_cftime_datetimes=False))
        x, y = np.meshgrid(ds["longitude"][:], ds["latitude"][:])
        mask = Polygon(border).contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
        mask &= np.isfinite(ds["t2m"][0])
        counts = blocks(mask)
        keep = counts > 0
        assert np.array_equal(counts[keep], grid.points)
        medians = {}
        for name in ("str", "t2m"):
            a = np.asarray(ds[name][:], dtype="float32")
            assert np.isfinite(a[:, mask]).all()
            b = blocks(np.where(mask, a, 0.0))[:, keep] / counts[keep].astype("float32")
            if name == "str":
                b /= 86400
            else:
                b -= 273.15
            medians[name] = np.median(b, axis=1)
    frame = pd.DataFrame(medians, index=dates)
    training = frame.loc[:"2020"]
    ref = training.groupby(training.index.month).median().loc[dates.month].to_numpy()
    delta = frame - ref
    ratio = frame["str"] / ref[:, 0]
    assert np.isclose(ratio.loc["2022-09":"2024-02"].median(), table(3).iloc[2]["Pendant"])
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 4.2), sharex=True, layout="constrained")
    for ax, name, color, unit in zip(axes, ("str", "t2m"), (rust, blue), ("W/m²", "°C")):
        ax.axvspan(pd.Timestamp("2022-09-01"), pd.Timestamp("2024-03-01"), color="#ffe5ca")
        ax.plot(dates, delta[name], color=color, lw=1.8)
        ax.axhline(0, color=ink, lw=.7)
        ax.set_ylabel(f"{name} ({unit})")
    axes[0].set_title("Departure from the 2015–2020 median for the same calendar month", loc="left")
    axes[1].set_xticks(dates[::12], dates[::12].strftime("%Y"))
    axes[1].set_xlim(dates[0], dates[-1])
    save(fig, "01_accumulations")


def resampling():
    scores = table(43)
    assert len(scores) == 6 * 5 * 4
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for ax, metric, title in zip(axes, ("F1 macro", "R Froide", "P Froide"),
                                 ("Macro F1", "Cold recall", "Cold precision")):
        pivot = scores.pivot_table(index="modèle", columns="politique", values=metric)
        diff = 100 * pivot[["Sous", "Sur", "Mixte"]].sub(pivot["Témoin"], axis=0)
        limit = np.abs(diff.to_numpy()).max()
        ax.imshow(diff, cmap="BrBG", vmin=-limit, vmax=limit, aspect="auto")
        for (i, j), value in np.ndenumerate(diff.to_numpy()):
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                    color="white" if abs(value) > .6 * limit else ink, fontsize=11)
        ax.set_xticks(range(3), ["Under", "Over", "Both"])
        ax.set_yticks(range(6), [models[m] for m in diff.index] if ax is axes[0] else [])
        ax.set_title(title)
    fig.suptitle("Percentage point change from the baseline, averaged over five samples")
    save(fig, "02_resampling")


def search_plot():
    trials = table(46)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
    for model, ax in zip(("KNN", "SVM"), axes):
        runs = trials[(trials["modèle"] == model) & (trials.phase != "Confirmation")]
        best = runs.pivot(index="tour", columns="graine", values="F1 macro").sort_index().cummax()
        assert best.shape == (8, 5)
        ax.plot(best, color=blue, alpha=.3)
        ax.plot(best.mean(axis=1), "o-", color=teal, label="Mean")
        ax.axvline(3.5, ls="--", color=rust)
        ax.set(xlabel="Trial", ylabel="Best macro F1 so far", xticks=range(1, 9))
        ax.set_title(models[model] + " · 3 initial and 5 guided trials")
        ax.legend(loc="lower right")
    save(fig, "03_bayesian_search")


def confusion_matrices():
    counts, test = table(17), table(14).set_index("Unnamed: 0")
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.95), layout="constrained")
    for (key, name), ax in zip(models.items(), axes.flat):
        cm = counts.loc[counts["Méthode"] == key].iloc[:, 2:5].to_numpy()
        assert cm.sum() == 130128 and np.isclose(cm.trace() / cm.sum(), test.loc[key, "Accuracy"])
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i, j in np.ndindex(3, 3):
            ax.text(j, i, f"{pct[i,j]:.1f}%", ha="center", va="center",
                    color="white" if pct[i,j] > 55 else ink, fontsize=10.5)
        ax.set(xticks=range(3), xticklabels=classes, yticks=range(3), yticklabels=classes)
        ax.set_title(f"{name} · F1 {test.loc[key, 'F1 macro']:.3f}", fontsize=12)
        ax.tick_params(length=0, labelsize=10)
    fig.supylabel("Observed class", fontsize=12)
    fig.supxlabel("Predicted class", fontsize=12)
    save(fig, "04_confusion_matrices")


def algeria(ax, values, title, colors, size, low=0, ticks=True):
    ax.set_facecolor("#f3f6f6")
    ax.scatter(grid.lon, grid.lat, c=values, cmap=ListedColormap(colors),
               s=size, marker="s", edgecolors="none", vmin=low-.5, vmax=low+len(colors)-.5)
    ax.plot(*border.T, lw=.65, color=ink)
    ax.set(xlim=(-9.5, 12.8), ylim=(18.3, 37.9), xticks=[-5, 0, 5, 10] if ticks else [],
           yticks=[20, 25, 30, 35] if ticks else [])
    ax.set_aspect(1 / np.cos(np.deg2rad(28)))
    ax.tick_params(labelsize=9, length=0)
    ax.set_title(title, loc="left", fontsize=12)


def patches(colors, labels):
    return [Patch(color=c, label=n) for c, n in zip(colors, labels)]


def december():
    obs = table(21).sort_values("bloc")
    assert np.allclose(obs.lat, grid.lat) and np.allclose(obs.lon, grid.lon)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), layout="constrained")
    for ax, col, title in zip(axes, ["prévue", "observée"], ["Random forest forecast", "Observed class"]):
        series = obs[col].map({"Froide": 0, "Modérée": 1, "Chaude": 2})
        assert series.notna().all()
        algeria(ax, series, title, palette, 11)
    errors = (obs["observée"] != obs["prévue"]).astype(int)
    assert errors.sum() == 1468
    algeria(axes[2], errors, "Errors in purple", ["#dee9e8", "#733c82"], 11)
    fig.legend(handles=patches(palette, classes), loc="outside lower center", ncol=3)
    save(fig, "05_december_2025")


def comparison():
    raw = table(28)
    labels = raw[raw["année"] == 2025].sort_values("bloc")
    temp = tracking[tracking["année"] == 2025].sort_values("bloc")["T"].to_numpy(dtype=float)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), layout="constrained")
    for j, (mode, caption) in enumerate([("Sans", "No PCA"), ("Avec", "PCA")]):
        for ax, method in zip(axes[j], ("K-Means", "DBSCAN", "AGNES", "AE + K-Means")):
            lab = labels[method + " · " + mode].to_numpy()
            rank = sorted(set(lab) - {-1}, key=lambda i: np.average(temp[lab == i], weights=grid.poids[lab == i]))
            assert len(rank) == 2
            codes = np.select([lab == rank[0], lab == rank[1]], [0, 1], default=-1)
            algeria(ax, codes, method + " · " + caption, ["#bdc8cd", blue, rust], 6, low=-1, ticks=False)
    fig.legend(handles=patches([blue, rust, "#bdc8cd"], ["Cooler", "Warmer", "Noise"]),
               loc="outside lower center", ncol=3)
    save(fig, "06_partitions_2025")


def maps_and_shares():
    trend = table(35).set_index("année")
    years = trend.index.to_numpy()
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.7), layout="constrained")
    for year, ax in zip(years, axes.flat):
        group = tracking[tracking["année"] == year].sort_values("bloc")
        lab = group.groupe.to_numpy() - 1
        area = 100 * np.average(lab == 1, weights=grid.poids)
        assert np.isclose(area, trend.loc[year, "G2 annuel (%)"])
        mark = "*" if trend.loc[year, "mois estimés"] else ""
        algeria(ax, lab, f"{year}{mark}   ·   {area:.1f}%", [blue, rust], 5.4, ticks=False)
    key = axes.flat[-1]
    key.axis("off")
    key.legend(handles=patches([blue, rust], ["G1 · Cooler", "G2 · Warmer"]), loc="center", fontsize=12)
    key.text(.5, .22, "* Radiation imputed for\nat least one month", ha="center",
             transform=key.transAxes, fontsize=10)
    save(fig, "07_annual_maps")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    axes[0].plot(years, trend["G2 annuel (%)"], "o-", c=rust, label="Refitted each year")
    axes[0].plot(years, trend["G2 fixe (%)"], "s--", c=blue, label="Fixed at 2015 centroids")
    axes[0].set_title("Area in the warmer cluster (%)", loc="left")
    axes[0].legend(fontsize=10)
    axes[1].bar(years[1:], trend["Δ annuel (%)"].iloc[1:], color=teal, width=.66)
    axes[1].set_title("Area switching clusters in one year (%)", loc="left")
    for ax in axes:
        ax.set_xticks(years[::2])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    save(fig, "08_area_changes")


if __name__ == "__main__":
    geo = json.loads((DATA / "dz.json").read_text(encoding="utf-8"))
    border = np.asarray(geo["features"][0]["geometry"]["coordinates"][0])
    grid = table(2).sort_values("bloc")
    tracking = table(33)
    for task in (control_plot, resampling, search_plot, confusion_matrices, december, comparison, maps_and_shares):
        task()
        print(task.__name__, "OK")

