"""Report figures for the Section 7 notebook. All inputs are aggregate portfolio series."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

INK, MUTED, GRID = "#172E46", "#496179", "#DCE4EB"
BLUE, TEAL, ORANGE, VIOLET = "#26589C", "#00796F", "#BF540B", "#7857AD"
COLORS = dict(S1=BLUE, S2=ORANGE, S3=TEAL, S4=VIOLET,
              S5=BLUE, S6=ORANGE, S7=TEAL, EW="#64748B")
_FONTS = {font.name for font in font_manager.fontManager.ttflist}
_CJK = next((name for name in ("Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC",
                               "Heiti TC", "Arial Unicode MS", "Noto Sans CJK SC")
             if name in _FONTS), None)


def text(zh, en):
    return zh if _CJK else en


def _canvas(rows, cols, title, height, note):
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(12, height),
                             facecolor="white", dpi=110)
    fig.subplots_adjust(left=.083, right=.979, top=1-1.24/height, bottom=.72/height,
                        wspace=.24, hspace=.48)
    fig.text(.038, 1-.15/height, title, size=17, weight="bold", color=INK, va="top")
    fig.text(.038, .14/height, note, size=10, color=MUTED, va="bottom")
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelsize=10, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig, axes


def _legend(fig, handles):
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
               bbox_to_anchor=(.038, 1-.57/fig.get_figheight()), borderaxespad=0,
               handlelength=2, columnspacing=1.8, labelcolor=INK, fontsize=10.5)


def _panel(ax, label):
    ax.set_title(label, fontsize=11, weight="bold", loc="left", color=INK, pad=9)


def _bars(ax, data, ticks, percent=True):
    x = np.arange(len(ticks))
    for offset, color, values in zip((-.19, .19), (BLUE, TEAL), data):
        bars = ax.bar(x+offset, values, width=.35, color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], color=INK, padding=3, size=9)
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, np.max(data)*1.23)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def _pairs(fig, labels):
    _legend(fig, [Patch(color=c, label=l) for c, l in zip((BLUE, TEAL), labels)])


def timing(reports, periods):
    """Show the cost-adjusted returns and magnitudes of losses on separate scales."""
    fig, axes = _canvas(1, 2, text("進場時機與法人篩選", "Entry timing and institutional buying"),
                        5.1, text("S1  公布後首日     S2  延後五日     S3  延後且 M > 0     S4  延後且 M ≤ 0",
                                  "S1  Day 1      S2  Day 6      S3  Day 6, M > 0      S4  Day 6, M ≤ 0"))
    _pairs(fig, periods)
    names = ["S1", "S2", "S3", "S4"]
    for ax, field, title, sign in zip(axes[0], ["CAGR %", "Max DD %"],
                                       [text("年化複合報酬率", "Net CAGR"),
                                        text("最大回撤幅度（越低越好）", "Maximum drawdown magnitude · lower is better")],
                                       [1, -1]):
        _panel(ax, title)
        _bars(ax, [sign*frame.loc[names, field].values for frame in reports], names)
    return fig


def thresholds(reports, periods):
    fig, axes = _canvas(2, 2, text("營收驚喜門檻與持有期", "Revenue surprise and holding period"),
                        7.6, text("橫軸為營收驚喜門檻。六組均於公布後首個交易日開盤進場。",
                                  "Each group enters at the first open after release. X is the revenue surprise."))
    _pairs(fig, [text("持有 20 日", "20 sessions"), text("持有 40 日", "40 sessions")])
    for row, (field, label) in enumerate([("CAGR %", text("年化複合報酬率", "Net CAGR")),
                                           ("Sharpe", text("夏普比率", "Sharpe ratio"))]):
        for ax, period, frame in zip(axes[row], periods, reports):
            _panel(ax, period + "   /   " + label)
            values = [[frame.loc[f"X{x}_{h}", field] for x in (1, 1.5, 2)] for h in (20, 40)]
            _bars(ax, values, ["X ≥ 1", "X ≥ 1.5", "X ≥ 2"], percent=row == 0)
        top = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(0, top)
    return fig


def performance(windows, periods, labels, title, drawdown=False):
    """Daily wealth relative to initial NAV. Each period has its own cash start."""
    fig, axes = _canvas(2 if drawdown else 1, 2, title, 7.7 if drawdown else 5.4,
                        text("各期起始淨值為 100。策略已扣交易成本。等權股票池未扣成本，亦未套用流動性門檻。",
                             "Each period starts at 100. Strategies are net of costs. The equal-weight reference is gross and unscreened for liquidity."))
    labels = dict(labels, EW=text("等權股票池", "Equal weight"))
    handles = []
    for ax_col, returns, period in zip(axes.T, windows, periods):
        wealth = 100*(1+returns[list(labels)]).cumprod()
        underwater = 100*(wealth/wealth.cummax().clip(lower=100)-1)
        for row, ax in enumerate(ax_col):
            values = underwater if row else wealth
            _panel(ax, period + "   /   " + (text("回撤", "Drawdown") if row else text("淨值", "Portfolio value")))
            for name in labels:
                bench = name == "EW"
                style = {"EW": "--", "S4": (0, (3, 3))}.get(name, "-")
                line = ax.plot(values.index, values[name], lw=1.35 if bench else 1.6,
                               color=COLORS[name], ls=style,
                               zorder=1 if bench else 2, label=labels[name])[0]
                if ax is axes[0, 0]:
                    handles.append(line)
            ax.axhline(0 if row else 100, color=MUTED, lw=.8, zorder=0)
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.set_xlim(values.index[0].replace(month=1, day=1), values.index[-1])
            if row:
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for pair in axes:
        lo, hi = min(ax.get_ylim()[0] for ax in pair), max(ax.get_ylim()[1] for ax in pair)
        for ax in pair:
            ax.set_ylim(lo, hi)
    _legend(fig, handles)
    return fig


def intervals(gaps, periods):
    fig, axes = _canvas(1, 1, text("動能篩選相對 S5 的年化報酬差距", "Net CAGR difference versus S5"),
                        4.75, text("單位為百分點。圓點為實際差距，橫線為 95% 配對區塊拔靴區間。虛線代表報酬相同。",
                                   "Percentage points. Dots show observed differences. Lines show 95% paired block bootstrap intervals. Zero means equal returns."))
    fig.subplots_adjust(left=.15, right=.70, top=.72)
    _pairs(fig, periods)
    ax = axes[0, 0]
    ax.grid(False)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=MUTED, lw=1.2, ls="--")
    ax.set_yticks([1, 0], ["S6 − S5", "S7 − S5"])
    ax.set_ylim(-.55, 1.55)
    for frame, color, offset in zip(gaps, (BLUE, TEAL), (.16, -.16)):
        for name, level in [("S6", 1), ("S7", 0)]:
            y = level + offset
            point, low, high = frame.loc[f"{name} minus S5"]
            ax.hlines(y, low, high, color=color, lw=2.3)
            ax.scatter(point, y, s=76, color=color, edgecolor="white", zorder=3)
            ax.text(1.04, y, f"{point:+.2f}    [{low:+.2f}, {high:+.2f}]",
                    transform=ax.get_yaxis_transform(), va="center", color=color,
                    family="DejaVu Sans Mono", size=10.5)
    ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
    return fig


def annual_comparison(years, oos_year, cutoff):
    """Show annual net returns for the three strategies in Table 7-A."""
    fig, ax = plt.subplots(figsize=(12, 5.45), facecolor="white")
    fig.subplots_adjust(left=.060, right=.975, bottom=.17, top=.71)
    fig.text(.037, .944, text("S1、S5 與 S6 的逐年報酬率", "Calendar-year returns of S1, S5 and S6"),
             fontsize=17, color=INK, weight="bold", va="top")
    fig.text(.037, .856, text("年度累積報酬率（%）", "Calendar-year return (%)"),
             fontsize=11, color=MUTED, va="top")
    x = np.arange(len(years))
    series = [
        ("S1", BLUE, text("S1   X ≥ 1，20 日", "S1   X ≥ 1, 20 days")),
        ("S5", TEAL, text("S5   X ≥ 2，40 日", "S5   X ≥ 2, 40 days")),
        ("S6", ORANGE, text("S6   S5 加正動能", "S6   S5 + positive momentum")),
    ]
    for j, (key, color, label) in enumerate(series):
        ax.bar(x + (j - 1) * .255, years[key], .225, label=label, color=color, zorder=3)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.07), frameon=False,
              ncol=3, fontsize=10, labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=10, pad=6)
    ax.set_xticks(x, [str(y) + ("*" if y == cutoff.year else "") for y in years.index])
    ax.set_xlim(-.58, len(x) - .42)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    low, high = ax.get_ylim()
    ax.set_ylim(min(-10, low), max(60, high))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.axhline(0, color=MUTED, lw=1)
    split = years.index.get_loc(oos_year)
    ax.axvline(split - .5, color=MUTED, ls=(0, (3, 4)), lw=.95)
    for group, label in [(x[:split], text("樣本內", "In sample")),
                         (x[split:], text("樣本外", "Out of sample"))]:
        ax.text(group.mean(), 1.015, label, transform=ax.get_xaxis_transform(),
                color=MUTED, ha="center", fontsize=10)
    note = text(
        f"* {cutoff.year} 年僅計至 {cutoff.month} 月 {cutoff.day} 日，未年化。三組報酬均已扣除交易成本。",
        f"* {cutoff.year} through {cutoff:%b} {cutoff.day}, unannualized. All returns are net of costs.",
    )
    fig.text(.037, .036, note, color=MUTED, fontsize=10)
    return fig


def render(plot, *args, **kwargs):
    """Use installed Traditional Chinese fonts, with English labels as a fallback."""
    with plt.rc_context({"font.family": ["DejaVu Sans"] + ([_CJK] if _CJK else []),
                         "axes.unicode_minus": True, "axes.facecolor": "white"}):
        return plot(*args, **kwargs)
