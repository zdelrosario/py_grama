__all__ = [
    "plot_contour",
    "pt_contour",
    "plot_corrtile",
    "pt_corrtile",
    "plot_scattermat",
    "pt_scattermat",
    "plot_hists",
    "pt_hists",
    "plot_sinew_inputs",
    "pt_sinew_inputs",
    "plot_sinew_outputs",
    "pt_sinew_outputs",
    "plot_auto",
    "pt_auto",
    "plot_list",
    "set_uqtheme",
    "theme_grama",
    "theme_uqbook",

    "qual1",
    "qual2",
    "qual3",
    "qual4",
]

from grama import (
    add_pipe,
    pipe,
    case_when,
    Intention,
    tf_pivot_longer,
    tf_outer,
    tf_select,
    tf_rename,
    tf_filter,
    tf_mutate,
)
from .string_helpers import str_replace


from pandas import melt

from toolz import curry

## Set color codes
##################################################
white = "#ffffff"
grey20 = "#2e2e2e"
grey50 = "#7d7d7d"
grey80 = "#cccccc"
black = "#000000"

# by David Nichols, https://davidmathlogic.com/colorblind/
qual1 = "#D81B60"
qual2 = "#1E88E5"
qual3 = "#FFC107"
qual4 = "#004D40"

## Helper functions
##################################################
def _sci_format(v):
    r"""Scientific format
    """
    return (
        ["{0:1.1e}".format(v[0])] +
        [""] * (len(v) - 2) +
        ["\n{0:1.1e}".format(v[-1])]
    )

## Function-specific plot functions
##################################################
## eval_contour
@curry
def plot_contour(df, var=None, out="out", level="level", aux=False, color="full"):
    r"""Plot 2d contours

    Plot contours. Usually called as a dispatch from plot_auto().

    Args:
        var (array of str): Variables for plot axes
        out (str): Name of output identifier column
        level (str): Name of level identifier column
        aux (bool): Auxillary variables present?
        color (str): Color mode; options: "full", "bw"

    Returns:
        ggplot: Contour image

    Examples::

        import grama as gr
        from grama.models import make_cantilever_beam
        md_beam = make_cantilever_beam()
        (
            md_beam
            >> gr.ev_contour(
                var=["w", "t"],
                out=["g_stress"],
                # Set auxilliary inputs to nominal levels
                df=gr.eval_nominal(md_beam, df_det="nom"),
            )
            >> gr.pt_auto()
        )

    """
    from plotnine import aes, geom_segment, ggplot

    # Check invariants
    if var is None:
        raise ValueError("Must provide input columns list as keyword var")
    if aux:
        raise ValueError(
            "Autoplot plot_contour not designed to handle auxiliary variables. " +
            "Regenerate contour data with fixed auxilary variables, " +
            "or try creating a manual plot."
        )

    if color == "full":
        return (
            df
            >> ggplot()
            + geom_segment(
                aes(
                    var[0],
                    var[1],
                    xend=var[0]+"_end",
                    yend=var[1]+"_end",
                    linetype=out,
                    color=level,
                )
            )
            + theme_grama()
        )
    elif color == "bw":
        return (
            df
            >> ggplot()
            + geom_segment(
                aes(
                    var[0],
                    var[1],
                    xend=var[0]+"_end",
                    yend=var[1]+"_end",
                    linetype=out,
                    group=level,
                )
            )
            + theme_grama()
        )
    else:
        raise ValueError("Color mode {} not recognized.".format(color))


plot_contour = add_pipe(plot_contour)
pt_contour = plot_contour

## tran_iocorr
# --------------------------------------------------
@curry
def plot_corrtile(df, var=None, out=None, corr=None, color="full"):
    r"""
    """
    from plotnine import (
        aes,
        element_text,
        geom_text,
        geom_tile,
        ggplot,
        scale_fill_gradient2,
        scale_fill_gradientn,
        theme,
    )

    if color == "full":
        return (
            df
            >> ggplot(aes(var, out))
            + geom_tile(aes(fill=corr))
            + scale_fill_gradient2(name="Corr", midpoint=0)
            + theme_grama()
            + theme(axis_text_x=element_text(angle=270))
        )
    elif color == "bw":
        DF = Intention()
        return (
            df
            >> tf_mutate(
                sign=case_when(
                    [DF[corr] > 0, "+"],
                    [DF[corr] < 0, "-"],
                    [True, None],
                )
            )
            >> ggplot(aes(var, out))
            + geom_tile(aes(fill=corr))
            + geom_text(aes(label="sign"), size=12, color="white")
            + scale_fill_gradientn(
                name="Corr",
                colors=("black", "white", "black"),
                values=(0, 0.5, 1),
            )
            + theme_grama()
            + theme(axis_text_x=element_text(angle=270))
        )
    else:
        raise ValueError("Color mode {} not recognized.".format(color))

plot_corrtile = add_pipe(plot_corrtile)
pt_corrtile = plot_corrtile

## tran_sobol
# --------------------------------------------------
@curry
def plot_sobol_outputs(df, idx=None, color="full"):
    r"""
    """
    from plotnine import (
        aes,
        element_text,
        geom_tile,
        ggplot,
        labs,
        scale_fill_gradient,
        theme,
    )

    df_data = (
        df
        >> tf_pivot_longer(
            columns=df.drop(idx, axis=1).columns,
            names_to="out",
            values_to="S"
        )
    )
    df_data[idx] = str_replace(df_data[idx], "^S_", "")

    if color == "full":
        return (
            df_data
            >> ggplot(aes(idx, "out"))
            + geom_tile(aes(fill="S"))
            + scale_fill_gradient(name="Sobol' Index", breaks=(0, 0.5, 1), limits=(0, 1))
            + theme_grama()
            + theme(axis_text_x=element_text(angle=270))
            + labs(
                x="var",
                y="out",
            )
        )
    elif color == "bw":
        return (
            df_data
            >> ggplot(aes(idx, "out"))
            + geom_tile(aes(fill="S"))
            + scale_fill_gradient(name="Sobol' Index", low="white", high="black", breaks=(0, 0.5, 1), limits=(0, 1))
            + theme_grama()
            + theme(axis_text_x=element_text(angle=270))
            + labs(
                x="var",
                y="out",
            )
        )
    else:
        raise ValueError("Color mode {} not recognized.".format(color))

pt_corrtile = plot_corrtile

## Sample
# --------------------------------------------------
@curry
def plot_scattermat(df, var=None, color="full"):
    r"""Create a scatterplot matrix

    Create a scatterplot matrix. Often used to visualize a design (set of inputs
    points) before evaluating the functions.

    Usually called as a dispatch from plot_auto().

    Args:
        var (list of strings): Variables to plot
        color (str): Color mode; value ignored as default vis is black & white

    Returns:
        plotnine.composition.Stack: Scatterplot matrix

    Examples::

        import grama as gr
        from grama.models import make_cantilever_beam
        md_beam = make_cantilever_beam()
        ## Dispatch from autoplotter
        (
            md_beam
            >> gr.ev_sample(n=100, df_det="nom", skip=True)
            >> gr.pt_auto()
        )
        ## Re-create plot without metadata
        (
            md_beam
            >> gr.ev_sample(n=100, df_det="nom")
            >> gr.pt_scattermat(var=md.var)
        )

    """
    from plotnine import (
        aes,
        annotate,
        element_text,
        geom_density,
        geom_point,
        ggplot,
        labs,
        scale_x_continuous,
        scale_y_continuous,
        theme,
    )
    from plotnine.composition import Beside, Stack

    if var is None:
        raise ValueError("Must provide input columns list as keyword var")

    ## Define helpers
    labels_blank = lambda v: [""] * len(v)
    breaks_min = lambda lims: (lims[0], 0.5 * (lims[0] + lims[1]), lims[1])

    ## Build grid of plots; arranged with plotnine composition below
    rows = []
    for i, v1 in enumerate(var):
        row = []
        for j, v2 in enumerate(var):
            ## Switch labels
            if j == 0:
                labels_y = _sci_format
            else:
                labels_y = labels_blank
            if i == len(var) - 1:
                labels_x = _sci_format
            else:
                labels_x = labels_blank

            ## Density
            if i == j:
                xmid = 0.5 * (
                    df[v1].min() + df[v1].max()
                )

                p = (
                    df
                    >> ggplot(aes(v1))
                    + geom_density()
                    + scale_x_continuous(
                        breaks=breaks_min,
                        labels=labels_x,
                    )
                    + scale_y_continuous(
                        breaks=breaks_min,
                        labels=labels_y,
                    )
                    + annotate(
                        "label",
                        x=xmid,
                        y=0,
                        label=v1,
                        va="bottom",
                    )
                    + theme_grama()
                    + labs(title=v1)
                )

            ## Scatterplot
            else:
                p = (
                    df
                    >> ggplot(aes(v2, v1))
                    + geom_point()
                    + scale_x_continuous(
                        breaks=breaks_min,
                        labels=labels_x,
                    )
                    + scale_y_continuous(
                        breaks=breaks_min,
                        labels=labels_y,
                    )
                    + theme_grama()
                    + theme(
                        axis_title=element_text(va="top", size=12),
                    )
                )

            row.append(p)
        rows.append(Beside(row))

    ## Arrange plots; rendered on display like a ggplot
    return Stack(rows)


plot_scattermat = add_pipe(plot_scattermat)
pt_scattermat = plot_scattermat


@curry
def plot_hists(df, out=None, color="full", **kwargs):
    r"""Construct histograms

    Create a set of histograms. Often used to visualize the results of random
    sampling for multiple outputs.

    Usually called as a dispatch from plot_auto().

    Args:
        out (list of strings): Variables to plot
        color (str): Color mode; value ignored as default vis is black & white

    Returns:
        Seaborn histogram plot

    Examples::

        import grama as gr
        from grama.models import make_cantilever_beam
        md_beam = make_cantilever_beam()
        ## Dispatch from autoplotter
        (
            md_beam
            >> gr.ev_sample(n=100, df_det="nom")
            >> gr.pt_auto()
        )
        ## Re-create without metadata
        (
            md_beam
            >> gr.ev_sample(n=100, df_det="nom")
            >> gr.pt_hists(out=md.out)
        )

    """
    from plotnine import (
        aes,
        facet_wrap,
        geom_histogram,
        ggplot,
        labs,
        scale_x_continuous,
        theme,
    )
    from mizani.breaks import breaks_extended

    if out is None:
        raise ValueError("Must provide input columns list as keyword out")

    return (
        df
        >> tf_pivot_longer(
            columns=out,
            names_to="var",
            values_to="value",
        )
        >> ggplot(aes("value"))
        + geom_histogram(bins=30)
        + facet_wrap("var", scales="free")
        # Few x-breaks per panel, so tick labels don't collide
        + scale_x_continuous(breaks=breaks_extended(n=3))
        + theme_grama()
        # NOTE: plotnine>=0.13 measures panel_spacing as a fraction of the
        # figure size (not inches); large values squash the facet panels
        + theme(panel_spacing=0.06)
        + labs(
            x="Output Value",
            y="Count",
        )
    )


plot_hists = add_pipe(plot_hists)
pt_hists = plot_hists

## Sinew plots
# --------------------------------------------------
@curry
def plot_sinew_inputs(df, var=None, color="full", sweep_ind="sweep_ind"):
    r"""Inspect a sinew design

    Create a scatterplot matrix with hues. Often used to visualize a sinew
    design before evaluating the model functions.

    Usually called as a dispatch from plot_auto().

    Args:
        df (Pandas DataFrame): Input design data
        var (list of strings): Variables to plot
        sweep_ind (string): Sweep index column in df
        color (str): Color mode; options: "full", "bw"

    Returns:
        plotnine.composition.Stack: Scatterplot matrix

    Examples::

        import grama as gr
        from grama.models import make_cantilever_beam
        md_beam = make_cantilever_beam()
        ## Dispatch from autoplotter
        (
            md_beam
            >> gr.ev_sinews(df_det="swp", skip=True)
            >> gr.pt_auto()
        )
        ## Re-create without metadata
        (
            md_beam
            >> gr.ev_sinews(df_det="swp")
            >> gr.pt_sinew_inputs(var=md.var)
        )

    """
    from plotnine import (
        aes,
        annotate,
        element_text,
        geom_point,
        ggplot,
        guides,
        scale_x_continuous,
        scale_y_continuous,
        theme,
        theme_void,
    )
    from plotnine.composition import Beside, Stack

    if var is None:
        raise ValueError("Must provide input columns list as keyword var")
    if not (color in ("full", "bw")):
        raise ValueError("Color mode {} not recognized.".format(color))

    ## Define helpers
    labels_blank = lambda v: [""] * len(v)
    breaks_min = lambda lims: (lims[0], 0.5 * (lims[0] + lims[1]), lims[1])

    ## Build grid of plots; arranged with plotnine composition below
    rows = []
    for i, v1 in enumerate(var):
        row = []
        for j, v2 in enumerate(var):
            ## Switch labels
            if j == 0:
                labels_y = _sci_format
            else:
                labels_y = labels_blank
            if i == len(var) - 1:
                labels_x = _sci_format
            else:
                labels_x = labels_blank

            ## Label
            if i == j:
                p = (
                    df
                    >> ggplot()
                    + annotate(
                        "label",
                        x=0,
                        y=0,
                        label=v1,
                    )
                    + theme_void()
                    + guides(color=None, linetype=None)
                )

            ## Scatterplot
            else:
                if color == "full":
                    p = (
                        df
                        >> ggplot(aes(v2, v1, color="factor("+sweep_ind+")"))
                        + geom_point(size=0.1)
                        + scale_x_continuous(
                            breaks=breaks_min,
                            labels=labels_x,
                        )
                        + scale_y_continuous(
                            breaks=breaks_min,
                            labels=labels_y,
                        )
                        + guides(color=None)
                        + theme_grama()
                        + theme(
                            axis_title=element_text(va="top", size=12),
                        )
                    )
                elif color == "bw":
                    p = (
                        df
                        >> ggplot(aes(v2, v1))
                        + geom_point(size=0.1)
                        + scale_x_continuous(
                            breaks=breaks_min,
                            labels=labels_x,
                        )
                        + scale_y_continuous(
                            breaks=breaks_min,
                            labels=labels_y,
                        )
                        + guides(color=None)
                        + theme_grama()
                        + theme(
                            axis_title=element_text(va="top", size=12),
                        )
                    )

            row.append(p)
        rows.append(Beside(row))

    ## Arrange plots; rendered on display like a ggplot
    return Stack(rows)


plot_sinew_inputs = add_pipe(plot_sinew_inputs)
pt_sinew_inputs = plot_sinew_inputs


@curry
def plot_sinew_outputs(
    df, var=None, out=None, sweep_ind="sweep_ind", sweep_var="sweep_var", color="full",
):
    r"""Construct sinew plot

    Create a relational lineplot with hues for each sweep. Often used to
    visualize the outputs of a sinew design.

    Usually called as a dispatch from plot_auto().

    Args:
        df (Pandas DataFrame): Input design data with output results
        var (list of strings): Variables to plot
        out (list of strings): Outputs to plot
        sweep_ind (string): Sweep index column in df
        sweep_var (string): Swept variable column in df
        color (str): Color mode; options: "full", "bw"

    Returns:
        Relational lineplot

    Examples::

        import grama as gr
        from grama.models import make_cantilever_beam
        md_beam = make_cantilever_beam()
        ## Dispatch from autoplotter
        (
            md_beam
            >> gr.ev_sinews(df_det="swp")
            >> gr.pt_auto()
        )
        ## Re-create without metadata
        (
            md_beam
            >> gr.ev_sinews(df_det="swp")
            >> gr.pt_sinew_inputs(var=md.var, out=md.out)
        )

    """
    from plotnine import (
        aes,
        element_rect,
        element_text,
        facet_grid,
        geom_line,
        ggplot,
        guides,
        labs,
        scale_x_continuous,
        scale_y_continuous,
        theme,
    )

    if var is None:
        raise ValueError("Must provide input columns list as keyword arg var")
    if out is None:
        raise ValueError("Must provide output columns list as keyword arg out")

    ## Prepare data
    # Gather inputs
    id_vars = [col for col in df.columns if col not in var]
    df_tmp = melt(df, id_vars, var, "_var", "_x")

    # Gather outputs
    id_vars = [col for col in df_tmp.columns if col not in out]
    df_plot = melt(df_tmp, id_vars, out, "_out", "_y")

    # Filter off-sweep values
    df_plot = df_plot[df_plot[sweep_var] == df_plot["_var"]]

    breaks_min = lambda lims: (lims[0], 0.5 * (lims[0] + lims[1]), lims[1])
    if color == "full":
        return (
            df_plot
            >> ggplot(aes(
                "_x",
                "_y",
                color="factor(" + sweep_ind + ")",
                group="factor(" + sweep_ind + ")",
            ))
            + geom_line()
            + facet_grid("_out~_var", scales="free")

            + scale_x_continuous(
                breaks=breaks_min,
                labels=_sci_format,
            )
            + scale_y_continuous(
                breaks=breaks_min,
                labels=_sci_format,
            )
            + guides(color=None)
            + theme_grama()
            + theme(
                strip_text_y=element_text(angle=270),
                panel_border=element_rect(color="black", size=0.5),
            )
            + labs(
                x="Input Value",
                y="Output Value",
            )
        )
    elif color == "bw":
        return (
            df_plot
            >> ggplot(aes(
                "_x",
                "_y",
                linetype="factor(" + sweep_ind + ")",
                group="factor(" + sweep_ind + ")",
            ))
            + geom_line()
            + facet_grid("_out~_var", scales="free")

            + scale_x_continuous(
                breaks=breaks_min,
                labels=_sci_format,
            )
            + scale_y_continuous(
                breaks=breaks_min,
                labels=_sci_format,
            )
            + guides(linetype=None)
            + theme_grama()
            + theme(
                strip_text_y=element_text(angle=0),
                panel_border=element_rect(color="black", size=0.5),
            )
            + labs(
                x="Input Value",
                y="Output Value",
            )
        )
    else:
        raise ValueError("Color mode {} not recognized.".format(color))


plot_sinew_outputs = add_pipe(plot_sinew_outputs)
pt_sinew_outputs = plot_sinew_outputs

## Autoplot dispatcher
## ##################################################
plot_list = {
    "contour": plot_contour,
    "sinew_inputs": plot_sinew_inputs,
    "sinew_outputs": plot_sinew_outputs,
    "sample_inputs": plot_scattermat,
    "sample_outputs": plot_hists,
    "iocorr": plot_corrtile,
    "sobol_outputs": plot_sobol_outputs,
}


@curry
def plot_auto(df, color="full"):
    r"""Automagic plotting

    Convenience tool for various grama outputs. Prints delegated plotting function, which can be called manually with different arguments for more tailored plotting.

    Args:
        df (DataFrame): Data output from appropriate grama routine. See gr.plot_list.keys() for list of supported methods.
        color (str): Color mode; options: "full", "bw"

    Returns:
        Plot results

    """
    try:
        d = df._plot_info
    except AttributeError:
        raise AttributeError(
            "'{}' object has no attribute _plot_info. Use plot_auto() for grama outputs only.".format(
                "DataFrame"
            )
        )

    try:
        plot_fcn = plot_list[d["type"]]
    except KeyError:
        raise KeyError("'{}' Plot type not implemented.".format(d["type"]))
    plt_kwargs = {key: value for key, value in d.items() if key != "type"}

    print("Calling {0:}....".format(plot_fcn.__name__))

    return plot_fcn(df, color=color, **plt_kwargs)


plot_auto = add_pipe(plot_auto)
pt_auto = plot_auto


## UQBook theme
## ##################################################
def set_uqtheme():
    """Override default geometry colors
    """
    from plotnine import geoms


    geoms.geom_histogram.DEFAULT_AES['fill'] = grey50
    geoms.geom_histogram.DEFAULT_AES['color'] = black

def theme_grama():
    from plotnine import (
        element_rect,
        element_text,
        theme,
        theme_minimal,
    )

    return (
        theme_minimal()
        + theme(
            axis_text=element_text(size=12),
            axis_title=element_text(size=14),
            strip_text=element_text(size=12),
            strip_text_y=element_text(size=12, vjust=0.75),
            strip_background=element_rect(color="black", fill="white", size=0.5),
            legend_title=element_text(size=12),
            legend_text=element_text(size=10),
        )
    )

def theme_uqbook():
    from plotnine import theme

    return (
        theme_grama()
        + theme(
            figure_size=(5, 3),
            legend_position="bottom",
            legend_box_spacing=0.5,
            legend_direction="horizontal",
        )
    )
