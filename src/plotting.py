
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation



def plot_rmse(rmse_dict, ax=None, figsize=(8, 4)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    for label, da in rmse_dict.items():
        color = ax._get_lines.get_next_color()
        color = "k" if (label.lower()=="control" or label.lower()=="ctrl") else "tab:orange"

        if "ensemble" in da.dims:
            ax.plot(da.time, da.T, color="k", lw=0.5, alpha=0.25)
            ax.plot([], [], color=color, lw=2)
        else:
            ax.plot(da.time, da, color=color, lw=3, label=label)

    ax.set(xlabel="Time [s]", ylabel="RMSE")
    ax.grid(alpha=0.25)
    ax.legend()
    
    ax.set_ylim(0,None)

    rmse_da_tot = np.sqrt((rmse_dict['EnsMean']**2).mean())
    ax.set_title(f"Total rmse (DA): {rmse_da_tot:.2f}")

    return ax


def plot_timeseries(da, da_true, da_ctrl, show_var, zlev="avg",
                    ax=None, figsize=(8, 4)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Select depth or average over depth
    if zlev in ("mean", "avg"):
        da = da.mean(dim="z")
        da_true = da_true.mean(dim="z")
        da_ctrl = da_ctrl.mean(dim="z")
        ylabel = f"{show_var}_avg [m/s]"
    elif isinstance(zlev, (int, float)):
        da = da.sel(z=zlev)
        da_true = da_true.sel(z=zlev)
        da_ctrl = da_ctrl.sel(z=zlev)
        ylabel = f"{show_var}(z={da.z.item():.0f}m) [m/s]"

    # Select variable if inputs are Datasets
    if isinstance(da, xr.Dataset):
        da = da[show_var]
        da_true = da_true[show_var]
        da_ctrl = da_ctrl[show_var]

    # Ensemble members
    ax.plot(da.time, da.T, c="k", lw=0.5, alpha=0.25)
    ax.plot([], [], c="k", lw=0.5, alpha=0.5, label="EnsMember")

    # Ensemble mean, truth, and control
    ax.plot(da.time, da.mean("ensemble"), c="tab:orange",
            lw=3, label="EnsMean")
    ax.plot(da_true.time, da_true, c="tab:green",
            lw=3, label="Truth")
    ax.plot(da_ctrl.time, da_ctrl.mean("ensemble"), c="k",
            lw=2, ls="--", label="Ctrl")

    ax.set(xlabel="Time [s]", ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend()

    return ax


def plot_parameter_estimation(
    truth: float,
    prior: np.ndarray,
    post: np.ndarray | None,
    name: str,
    unit: str | None = None,
    ax= None
):
    """Plot prior and posterior parameter ensembles against the true value."""

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.2, 4), layout="constrained")
    else:
        fig = ax.get_figure()

    rng = np.random.default_rng(42)
    truth = np.asarray(truth).item()

    ensembles = [(prior, "#4477AA", "Prior")]
    if post is not None:
        ensembles.append((post, "#CC6633", "Posterior"))

    labels = []
    for i, (x, color, label) in enumerate(ensembles):

        x = np.asarray(x).ravel()
        jitter = rng.uniform(-0.05, 0.05, x.size) #np.zeros(x.size)

        ax.scatter(i + jitter, x, s=18, c=color, alpha=0.45,
                   edgecolors="none", zorder=2)
        ax.scatter(i, x.mean(), s=95, c=color,
                   edgecolors="white", linewidths=1.2, zorder=3)

        labels.append(f"{label}\nMean: {x.mean():.3g}")

    ax.axhline(truth, color="0.15", ls="--", lw=1.4,
               label=f"Truth: {truth:.3g}", zorder=1)

    ax.set(title=name, ylabel=unit, xlim=(-0.45, len(ensembles) - 0.55))
    ax.set_xticks(range(len(ensembles)), labels)
    ax.tick_params(axis="both", labelsize=9, length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(y=0.12)
    ax.legend(frameon=False, fontsize=9, loc="best")

    return ax



def animate_ekman(
    data: dict[str, xr.DataArray],
    observations: tuple[np.ndarray, np.ndarray] | None = None,
    obs_time: float = 3600,
    step: int = 30,
    interval: int = 100,
    figsize: tuple = (7, 7),
    suptitle: str|None = None,
    styles: dict[str, dict] | None = None,
    bl_members: xr.DataArray | None = None,
    bl_truth: xr.DataArray | None = None,
    bl_updated: xr.DataArray | None = None,
):
    """
    Animate vertical profiles of multiple DataArrays.

    Parameters
    ----------
    data : dict[str, xr.DataArray]
        Mapping from legend labels to DataArrays.
        Expected dimensions:
            (time, z)
            (time, ensemble, z)

        Arrays with an ensemble dimension show individual
        members and the ensemble mean.

    observations : tuple, optional
        (u_obs, obs_heights), plotted at obs_time.

    obs_time : float
        Time at which observations are shown, in seconds.

    step : int
        Frame stride.

    interval : int
        Delay between frames in milliseconds.

    styles : dict, optional
        Matplotlib line styles per dataset label.
        Example:
            {"Truth": {"color": "tab:green", "lw": 3}}
    """

    if not data:
        raise ValueError("data must contain at least one DataArray")

    styles = styles or {}

    fig, ax = plt.subplots(figsize=figsize)

    # Use the first DataArray as time reference
    reference = next(iter(data.values()))
    times = reference.time.values

    # Automatic color assignment
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    artists = {}
    all_lines = []

    for idx, (label, da) in enumerate(data.items()):

        color = colors[idx % len(colors)]
        style = {
            "color": color,
            "lw": 2.5,
            **styles.get(label, {}),
        }

        if "ensemble" in da.dims:
            # Individual ensemble members
            members = [
                ax.plot(
                    [], [],
                    color=style["color"],
                    lw=0.7,
                    alpha=0.25,
                    label=label if j == 0 else "_nolegend_",
                    zorder=1,
                )[0]
                for j in range(da.sizes["ensemble"])
            ]

            artists[label] = {
                "data": da,
                "members": members,
            }

            all_lines.extend(members)

        else:
            line, = ax.plot(
                [], [],
                **style,
                label=label,
                zorder=10,
            )

            artists[label] = {
                "data": da,
                "line": line,
            }

            all_lines.append(line)

    # Observations
    obs_line = None
    obs_idx = None

    if observations is not None:
        u_obs, obs_heights = observations

        obs_idx = int(np.argmin(np.abs(times - obs_time)))

        obs_line, = ax.plot(
            [], [], "o",
            color="tab:green",
            markersize=10,
            markeredgecolor="k",
            markeredgewidth=0.8,
            label="Observations",
            zorder=20,
        )
        all_lines.append(obs_line)

    # Axis limits
    xmin = min(float(da.min()) for da in data.values())
    xmax = max(float(da.max()) for da in data.values())

    zmin = min(float(da.z.min()) for da in data.values())
    zmax = max(float(da.z.max()) for da in data.values())

    if observations is not None:
        xmin = min(xmin, float(np.min(u_obs)))
        xmax = max(xmax, float(np.max(u_obs)))
        zmin = min(zmin, float(np.min(obs_heights)))
        zmax = max(zmax, float(np.max(obs_heights)))

    ax.set(
        xlabel="u [m/s]",
        ylabel="z [m]",
        xlim=(xmin, xmax + 0.2),
        ylim=(zmin, zmax),
    )

    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")





    # BL height markers
    fig.subplots_adjust(right=0.88)

    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color("k")

    transform = ax.get_yaxis_transform()

    bl_artists = []

    for da, xpos, color, ms, alpha in [
        (bl_members, 0.985, "k",          4, 0.35),
        (bl_truth,   0.985, "tab:green",  9, 1.00),
        (bl_updated, 1.015, "tab:orange", 5, 0.50),
    ]:
        if da is not None:
            line, = ax.plot(
                [], [], "o",
                transform=transform,
                color=color,
                markersize=ms,
                alpha=alpha,
                markeredgewidth=0,
                clip_on=False,
                zorder=30,
            )

            bl_artists.append((da, line, xpos))
            all_lines.append(line)


    def update(i):

        for label, item in artists.items():

            da = item["data"]

            if "members" in item:
                profile = da.isel(time=i)

                for j, line in enumerate(item["members"]):
                    line.set_data(
                        profile.isel(ensemble=j).values,
                        da.z.values,
                    )

            else:
                item["line"].set_data(
                    da.isel(time=i).values,
                    da.z.values,
                )

        if obs_line is not None:
            if i == obs_idx:
                obs_line.set_data(u_obs, obs_heights)
            else:
                obs_line.set_data([], [])


        # # ===================================================================
        # # Check whether updated BL heights are available
        # has_update = False

        # if bl_updated is not None:
        #     if "time" in bl_updated.dims:
        #         if times[i] in bl_updated.time.values:
        #             has_update = np.isfinite(
        #                 bl_updated.sel(time=times[i]).values
        #             ).any()
        #     else:
        #         has_update = i == np.argmin(np.abs(times - obs_time))

        # # Update BL height markers
        # for da, line, xpos in bl_artists:

        #     # Hide ensemble markers on the left during updates
        #     if da is bl_members and xpos < 1 and has_update:
        #         line.set_data([], [])
        #         continue

        #     # Show posterior markers only during updates
        #     if xpos > 1:
        #         if not has_update:
        #             line.set_data([], [])
        #             continue

        #         line.set_color("tab:orange")

        #     if "time" in da.dims:
        #         if times[i] not in da.time.values:
        #             line.set_data([], [])
        #             continue

        #         heights = da.sel(time=times[i]).values
        #     else:
        #         heights = da.values

        #     heights = np.asarray(heights).ravel()
        #     heights = heights[np.isfinite(heights)]

        #     line.set_data(np.full(heights.size, xpos), heights)
        # # ===================================================================

        ax.set_title(f"Time = {times[i] / 3600:.1f} h")

        return all_lines

    frames = set(range(0, len(times), step))

    if obs_idx is not None:
        frames.add(obs_idx)

    # # ===================================================================
    # if bl_updated is not None:
    #     if "time" in bl_updated.dims:
    #         frames.update(
    #             np.flatnonzero(
    #                 np.isin(times, bl_updated.time.values)
    #             )
    #         )
    #     else:
    #         frames.add(np.argmin(np.abs(times - obs_time)))
    # # ===================================================================


    ani = FuncAnimation(
        fig,
        update,
        frames=sorted(frames),
        interval=interval,
    )

    if suptitle is not None:
        fig.suptitle(suptitle, ha="left", fontfamily="monospace", x=0.1)

    plt.close(fig)
    return ani



def ekman_plotting(ekman_output, show_kalman_gain=False, show_var="u"):
    o = ekman_output

    # ====================================================================================================
    # --- Plot time-series of error and wind

    # --- Time series and parameter estimation
    fig, ax = plt.subplots(
        nrows=2, ncols=2, figsize=(12.5, 7),
        gridspec_kw={"width_ratios": [3, 1]},
        layout="constrained",
    )

    # Left column: time series
    plot_rmse(o.rmse_dict, ax=ax[0, 0])
    plot_timeseries(
        da=o.ds_assim[show_var], 
        da_true=o.ds_true[show_var], 
        da_ctrl=o.ds_ctrl[show_var], 
        show_var=show_var, zlev="mean", ax=ax[1, 0])

    # Right column: parameter estimation
    p = o.parameter_state

    plot_parameter_estimation(
        p.ug_true, p.ug_prior, p.ug_posterior,
        "Geostrophic wind", "ug [m/s]",
        ax=ax[0, 1],
    )

    plot_parameter_estimation(
        p.h_true, p.h_prior, p.h_posterior,
        "BL-height", "h [m]",
        ax=ax[1, 1],
    )

    # plot_parameter_estimation(
    #     p.z0_true, p.z0_prior, p.z0_posterior,
    #     "Roughness length", "z0 [m]",
    #     ax=ax[1, 1],
    # )

    # --- plot Kalman gain
    if show_kalman_gain:
        state_idx = 2

        K = o.assim_state.kalman_gain
        maxval = max(np.abs(np.min(K[:state_idx,:])), np.max(K[:state_idx,:]))
        plt.matshow(K[:state_idx,:], cmap="RdBu", vmin=-maxval, vmax=maxval)
        plt.colorbar()
        plt.title("Kalman Gain")
        plt.xlabel("Obs-Height [m]")
        plt.ylabel("State Variable")

        plt.show()

    # ---- Annimation
    data = {
        "Members": o.ds_assim[show_var],
        "EnsMean": o.ds_assim[show_var].mean(dim="ensemble"),
        "Ctrl EnsMean": o.ds_ctrl[show_var].mean(dim="ensemble"),
        "Truth": o.ds_true[show_var],
    }

    styles={
        "Members": {"color": "k"},
        "EnsMean": {"color": "tab:orange"},
        "Ctrl EnsMean": { "color": "black", "ls": "--", "lw": 2.5},
        "Truth": {"color": "tab:green", "lw": 3},
    }
    ds_obs = o.obs_state.ds_obs
    
    
    ani = animate_ekman(
        data,
        observations=(ds_obs[show_var], ds_obs.z.values),
        obs_time=ds_obs.time.item(),
        step=30,
        styles=styles,
        # suptitle=suptitle+f"   (N={ens.n_members})"
    )

    # ani = animate_ekman(
    #     data,
    #     observations=(ds_obs[show_var], ds_obs.z.values),
    #     obs_time=ds_obs.time.item(),
    #     step=30,
    #     styles=styles,
    #     bl_members=o.ds_assim["h"],
    #     bl_truth=o.ds_true["h"],
    #     bl_updated=None,  # Replace with posterior BL heights
    # )

    return ani

