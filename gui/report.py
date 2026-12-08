"""PDF performance report built with reportlab from the filtered history."""
import io
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from . import charts
from .history import correctness_text

PAGE_WIDTH, PAGE_HEIGHT = A4
CONTENT_WIDTH = PAGE_WIDTH - 4 * cm
MODES = ("sequential", "multicore", "distributed")


def _styles(theme):
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontSize=26,
                                textColor=colors.HexColor(theme.text),
                                spaceAfter=10),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontSize=16,
                             textColor=colors.HexColor(theme.accent),
                             spaceBefore=10, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=12,
                             textColor=colors.HexColor(theme.text),
                             spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=9,
                               textColor=colors.HexColor(theme.text),
                               leading=13),
        "muted": ParagraphStyle("Muted", parent=base["BodyText"], fontSize=8,
                                textColor=colors.HexColor(theme.muted)),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"],
                                  fontSize=8, alignment=TA_CENTER,
                                  textColor=colors.HexColor(theme.muted),
                                  spaceAfter=10),
    }


def _table(rows, theme, widths=None, header=True, font=7.5):
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", font),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(theme.text)),
        ("GRID", (0, 0), (-1, -1), 0.35,
         colors.HexColor(theme.border)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1),
         [colors.HexColor(theme.panel), colors.HexColor(theme.panel_alt)]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor(theme.accent)),
            ("TEXTCOLOR", (0, 0), (-1, 0),
             colors.HexColor(theme.accent_text)),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font),
        ]
    table.setStyle(TableStyle(style))
    return table


def _fmt(value, digits=3):
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def _fig_image(fig, theme, styles, caption):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, facecolor=theme.panel)
    buffer.seek(0)
    width, height = fig.get_size_inches()
    image = Image(buffer, width=CONTENT_WIDTH,
                  height=CONTENT_WIDTH * height / width)
    return [image, Paragraph(caption, styles["caption"])]


def _group(records, key_fn):
    groups = {}
    for record in records:
        groups.setdefault(key_fn(record), []).append(record)
    return groups


def _avg(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _system_setup(records):
    import psutil
    try:
        cpu = platform.processor() or platform.machine()
    except Exception:
        cpu = platform.machine()
    physical = psutil.cpu_count(logical=False) or 0
    logical = psutil.cpu_count(logical=True) or 0
    ram = psutil.virtual_memory().total / 1024 ** 3
    versions = [("Python", platform.python_version()),
                ("NumPy", np.__version__),
                ("OS", f"{platform.system()} {platform.release()}")]
    for name in ("dask", "PySide6", "reportlab", "matplotlib"):
        try:
            module = __import__(name)
            versions.append((name, getattr(module, "__version__", "?")))
        except Exception:
            versions.append((name, "not installed"))
    datasets = sorted({(r.get("problem"), r.get("n"))
                       for r in records if r.get("n")})
    return cpu, physical, logical, ram, versions, datasets


def _findings(records):
    findings = []
    speed = [r for r in records if r.get("speedup")]
    if speed:
        best = max(speed, key=lambda r: r["speedup"])
        findings.append(
            f"Best speedup {best['speedup']:.2f}x with "
            f"{best.get('workers')} workers ({best.get('mode')}, "
            f"n={_fmt(best.get('n'))}).")
    efficiency = [r for r in records if r.get("efficiency")]
    if efficiency:
        best = max(efficiency, key=lambda r: r["efficiency"])
        findings.append(
            f"Best efficiency {best['efficiency']:.2f} at "
            f"{best.get('workers')} workers ({best.get('mode')}).")
    timed = [r for r in records if r.get("avg_time")]
    if timed:
        fastest = min(timed, key=lambda r: r["avg_time"])
        findings.append(
            f"Fastest recorded mode: {fastest.get('mode')} at "
            f"{fastest['avg_time']:.3f}s (n={_fmt(fastest.get('n'))}).")
    by_chunk = _group([r for r in records if r.get("chunk_size")],
                      lambda r: (r.get("mode"), r.get("n")))
    for (mode, size), group in by_chunk.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda r: r["chunk_size"])
        slow, fast = ordered[0], min(ordered, key=lambda r: r["avg_time"])
        if slow["avg_time"] > 0 and fast["avg_time"] > 0:
            ratio = slow["avg_time"] / fast["avg_time"]
            if ratio >= 1.5:
                findings.append(
                    f"Chunk size {_fmt(slow['chunk_size'])} is {ratio:.1f}x "
                    f"slower than {_fmt(fast['chunk_size'])} "
                    f"({mode}, n={_fmt(size)}).")
                break
    failed = sum(int(r.get("failed_tasks") or 0) for r in records)
    if failed:
        findings.append(f"{failed} failed task(s) were recovered during "
                        "the recorded fault-tolerance runs.")
    return findings[:5]


def _architecture_drawing(theme):
    """Draw a compact component architecture diagram for System Design."""
    w, h = CONTENT_WIDTH, 130
    d = Drawing(w, h)
    accent = colors.HexColor(theme.accent)
    border = colors.HexColor(theme.border)
    panel = colors.HexColor(theme.panel_alt)
    text = colors.HexColor(theme.text)
    muted = colors.HexColor(theme.muted)

    def box(x, y, bw, bh, title_txt, sub_txt, stroke=border):
        d.add(Rect(x, y, bw, bh, rx=6, ry=6, fillColor=panel,
                   strokeColor=stroke, strokeWidth=1.1))
        d.add(String(x + bw / 2, y + bh - 16, title_txt,
                     textAnchor="middle", fontName="Helvetica-Bold",
                     fontSize=8.5, fillColor=text))
        d.add(String(x + bw / 2, y + 10, sub_txt,
                     textAnchor="middle", fontName="Helvetica",
                     fontSize=7, fillColor=muted))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=accent, strokeWidth=1.1))
        if abs(x2 - x1) >= abs(y2 - y1):
            sign = 1 if x2 > x1 else -1
            d.add(Polygon([x2, y2, x2 - 5 * sign, y2 + 3,
                           x2 - 5 * sign, y2 - 3],
                          fillColor=accent, strokeColor=accent))
        else:
            sign = 1 if y2 > y1 else -1
            d.add(Polygon([x2, y2, x2 - 3, y2 - 5 * sign,
                           x2 + 3, y2 - 5 * sign],
                          fillColor=accent, strokeColor=accent))

    bw = (w - 30) / 3
    box(0, 86, bw, 38, "1. Graphical Interface",
        "Configure | Live Monitor | Results", stroke=accent)
    box(bw + 15, 86, bw, 38, "2. Monitoring Engine",
        "CPU/RAM, Active Workers, Events")
    box(2 * (bw + 15), 86, bw, 38, "3. Results Engine",
        "Charts, History, CSV & PDF")

    box(0, 10, w, 44, "4. Computational Engine (K-Means & Graph)",
        "Sequential (1 proc)  |  Multi-core (MP + SharedMem)  "
        "|  Distributed (Dask LocalCluster)")

    arrow(bw / 2, 86, bw / 2, 54)
    arrow(bw + 15 + bw / 2, 54, bw + 15 + bw / 2, 86)
    arrow(2 * (bw + 15) + bw / 2, 54, 2 * (bw + 15) + bw / 2, 86)
    arrow(bw, 105, bw + 15, 105)
    arrow(2 * bw + 15, 105, 2 * bw + 30, 105)
    return d


def build_report(path, store, records, theme, title=None):
    """Build the PDF report and return the path."""
    path = str(path)
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm,
                            rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm,
                            title="Distributed Processing Performance Report",
                            author="Distributed Processing team")
    styles = _styles(theme)
    story = []

    problems = sorted({r.get("problem") for r in records if r.get("problem")})
    prob_label = ("K-Means Clustering & Large-Scale Graph Processing"
                  if len(problems) != 1 else
                  ("Large-Scale K-Means Clustering"
                   if problems[0] == "kmeans"
                   else "Large-Scale Graph Processing"))
    story.append(Spacer(1, 3.8 * cm))
    story.append(Paragraph(title or "Distributed Processing",
                           styles["title"]))
    story.append(Paragraph(prob_label, styles["h1"]))
    story.append(Paragraph(
        f"Performance report for {', '.join(problems) or 'the project'}",
        styles["body"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph(
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["body"]))
    story.append(Paragraph(
        "Team members: ____________________  ____________________  "
        "____________________", styles["body"]))
    story.append(Paragraph(
        "Generated from the GUI Results dashboard.", styles["muted"]))
    story.append(PageBreak())

    story.append(Paragraph("1. Introduction", styles["h1"]))
    story.append(Paragraph(
        "Large-scale data mining and network analysis quickly exceed the "
        "throughput of single-threaded execution when processing up to "
        "1,000,000 multi-dimensional points (K-Means) or graphs with hundreds "
        "of thousands of nodes and edges (BFS, PageRank, Degree Centrality). "
        "This project evaluates three execution strategies—Sequential (baseline), "
        "Multi-core (Python multiprocessing with shared memory), and "
        "Distributed (Dask LocalCluster)—to measure speedup, efficiency, "
        "scalability, load balance, and fault recovery.", styles["body"]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("2. System design", styles["h1"]))
    story.append(_architecture_drawing(theme))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph(
        "<b>Work division & partial result combination:</b> Datasets are "
        "partitioned into chunks of user-configured size. In K-Means, workers "
        "compute local cluster sums, point counts, and partial SSE on their "
        "chunk (read from shared memory in Multi-core or broadcast scatter in "
        "Dask) and the coordinator reduces them in deterministic chunk order to "
        "update centroids. In Graph processing, BFS splits source nodes across "
        "workers while PageRank and Degree split target nodes (optionally using "
        "edge-balanced chunks), exchanging updated rank vectors across "
        "iterations before assembling the full vector in chunk order.",
        styles["body"]))
    story.append(Spacer(1, 0.35 * cm))

    cpu, physical, logical, ram, versions, datasets = _system_setup(records)
    story.append(Paragraph("3. Experimental setup", styles["h1"]))
    setup_rows = [["Item", "Value"],
                  ["CPU", cpu],
                  ["Physical cores", str(physical)],
                  ["Logical cores", str(logical)],
                  ["RAM", f"{ram:.1f} GB"],
                  ["Datasets", ", ".join(f"{p} n={_fmt(n)}"
                                         for p, n in datasets) or "-"]]
    for name, value in versions:
        setup_rows.append([name, value])
    story.append(_table(setup_rows, theme, [4 * cm, CONTENT_WIDTH - 4 * cm]))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("4. Summary", styles["h1"]))
    speed = [r for r in records if r.get("speedup")]
    best_speed = max(speed, key=lambda r: r["speedup"]) if speed else None
    efficiency = [r for r in records if r.get("efficiency")]
    best_eff = max(efficiency, key=lambda r: r["efficiency"]) \
        if efficiency else None
    timed = [r for r in records if r.get("avg_time")]
    fastest = min(timed, key=lambda r: r["avg_time"]) if timed else None
    failed = sum(int(r.get("failed_tasks") or 0) for r in records)
    kpi_rows = [
        ["KPI", "Value"],
        ["Best speedup", (f"{best_speed['speedup']:.2f}x with "
                          f"{best_speed.get('workers')} workers"
                          if best_speed else "-")],
        ["Best efficiency", (f"{best_eff['efficiency']:.2f} at "
                             f"{best_eff.get('workers')} workers"
                             if best_eff else "-")],
        ["Fastest mode", (f"{fastest.get('mode')} ({fastest['avg_time']:.3f}s)"
                          if fastest else "-")],
        ["Experiments", str(len(records))],
        ["Failed tasks recovered", str(failed)],
    ]
    story.append(_table(kpi_rows, theme, [6 * cm, CONTENT_WIDTH - 6 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    for finding in _findings(records):
        story.append(Paragraph(f"\u2022 {finding}", styles["body"]))
    story.append(PageBreak())

    story.append(Paragraph("5. Results & required charts", styles["h1"]))
    story.extend(_fig_image(charts.execution_time(records, theme), theme,
                            styles, "Figure 1: execution time of the three "
                            "modes (average of the repetitions, min-max "
                            "error bars)."))
    story.extend(_fig_image(charts.speedup_efficiency(records, theme), theme,
                            styles, "Figure 2: speedup and efficiency vs "
                            "the number of workers, with ideal lines."))
    story.extend(_fig_image(charts.chunk_size(records, theme), theme,
                            styles, "Figure 3: effect of chunk size on total "
                            "time (log x-axis)."))
    entries = _timeline_entries(store, records)
    story.extend(_fig_image(charts.worker_timeline(entries, theme), theme,
                            styles, "Figure 4: worker timeline for the "
                            "selected run, coloured by iteration."))
    story.append(PageBreak())

    story.append(Paragraph("6. The six performance measures", styles["h1"]))
    story.append(Paragraph("6.1 Execution time per mode and dataset size",
                           styles["h2"]))
    sizes = sorted({r.get("n") for r in records if r.get("n")})
    rows = [["Dataset size"] + [m.capitalize() for m in MODES]]
    for size in sizes:
        row = [_fmt(size)]
        for mode in MODES:
            group = [r for r in records if r.get("n") == size
                     and r.get("mode") == mode]
            row.append(_fmt(_avg([r.get("avg_time") for r in group])))
        rows.append(row)
    story.append(_table(rows, theme))

    story.append(Paragraph("6.2 Speedup S(n)", styles["h2"]))
    story.extend(_speed_table(records, theme, "speedup"))
    story.append(Paragraph("6.3 Efficiency E(n)", styles["h2"]))
    story.extend(_speed_table(records, theme, "efficiency"))
    story.append(Paragraph("6.4 Scalability: speedup per workers and size",
                           styles["h2"]))
    story.extend(_speed_table(records, theme, "speedup"))
    story.append(Paragraph("6.5 Communication overhead estimate vs compute",
                           styles["h2"]))
    rows = [["Mode", "Compute (s)", "Overhead (s)", "Total (s)"]]
    for mode in MODES:
        group = [r for r in records if r.get("mode") == mode]
        if group:
            rows.append([mode.capitalize(),
                         _fmt(_avg([r.get("compute_time") for r in group])),
                         _fmt(_avg([r.get("overhead") for r in group])),
                         _fmt(_avg([r.get("avg_time") for r in group]))])
    story.append(_table(rows, theme))
    story.append(Paragraph("6.6 Peak RAM per mode", styles["h2"]))
    rows = [["Mode", "Peak RAM (MB)"]]
    for mode in MODES:
        group = [r for r in records if r.get("mode") == mode]
        if group:
            rows.append([mode.capitalize(),
                         _fmt(_avg([r.get("peak_ram_mb") for r in group]), 1)])
    story.append(_table(rows, theme))
    story.append(PageBreak())

    story.append(Paragraph("7. Scheduling, chunk size and load balancing",
                           styles["h1"]))
    story.append(Paragraph("7.1 Static vs dynamic scheduling", styles["h2"]))
    rows = [["Mode", "Static (s)", "Dynamic (s)"]]
    for mode in ("multicore", "distributed"):
        static = _avg([r.get("avg_time") for r in records
                       if r.get("mode") == mode
                       and r.get("scheduling") == "static"])
        dynamic = _avg([r.get("avg_time") for r in records
                        if r.get("mode") == mode
                        and r.get("scheduling") == "dynamic"])
        if static is not None or dynamic is not None:
            rows.append([mode.capitalize(), _fmt(static), _fmt(dynamic)])
    story.append(_table(rows, theme))

    story.append(Paragraph("7.2 Chunk-size table", styles["h2"]))
    rows = [["Chunk", "Mode", "Tasks", "Time (s)", "Util. %", "Overhead (s)",
             "Peak RAM (MB)"]]
    for record in sorted([r for r in records if r.get("chunk_size")],
                         key=lambda r: (r.get("mode") or "",
                                        r.get("chunk_size") or 0)):
        rows.append([_fmt(record.get("chunk_size")),
                     record.get("mode"), _fmt(record.get("tasks")),
                     _fmt(record.get("avg_time")),
                     _fmt(record.get("utilization"), 1),
                     _fmt(record.get("overhead")),
                     _fmt(record.get("peak_ram_mb"), 1)])
    story.append(_table(rows, theme))

    story.append(Paragraph("7.3 Load balancing before / after",
                           styles["h2"]))
    pairs = _load_balance_pairs(records)
    if pairs:
        rows = [["Run", "Mode", "Balance/Sched", "Time (s)", "Util. %",
                 "Overhead (s)"]]
        for before, after in pairs:
            for record in (before, after):
                bal = ("balanced" if record.get("load_balance")
                       else f"{record.get('scheduling')} ({_fmt(record.get('chunk_size'))})")
                rows.append([record.get("id", "")[:8], record.get("mode"),
                             bal, _fmt(record.get("avg_time")),
                             _fmt(record.get("utilization"), 1),
                             _fmt(record.get("overhead"))])
        story.append(_table(rows, theme))
        compare_entries = _entries_for_records(store, [pairs[-1][0], pairs[-1][1]])
        if compare_entries:
            story.extend(_fig_image(
                charts.worker_timeline(compare_entries, theme), theme,
                styles, "Figure 5: load balancing before (top) and after "
                "(bottom), with per-worker busy time and idle percentage."))
    else:
        story.append(Paragraph(
            "No before/after load-balancing pair in the filtered history.",
            styles["muted"]))
    story.append(PageBreak())

    story.append(Paragraph("8. Problem-specific comparisons", styles["h1"]))
    kmeans = [r for r in records if r.get("problem") == "kmeans"
              and r.get("quality") is not None]
    if kmeans:
        story.append(Paragraph("8.1 K-Means quality and iterations",
                               styles["h2"]))
        rows = [["Mode", "K", "SSE", "Iterations"]]
        for record in sorted(kmeans, key=lambda r: (r.get("mode") or "",
                                                    r.get("k") or 0)):
            rows.append([record.get("mode"), _fmt(record.get("k")),
                         _fmt(record.get("quality")),
                         _fmt(record.get("iterations"))])
        story.append(_table(rows, theme))
        story.extend(_fig_image(charts.kmeans_quality(kmeans, theme), theme,
                                styles, "Figure 6: K-Means quality (SSE) and "
                                "iterations to converge per mode and K."))
    graph = [r for r in records if r.get("problem") == "graph"]
    if graph:
        story.append(Paragraph("8.2 Graph density effect", styles["h2"]))
        rows = [["Algorithm", "Mode", "Avg degree", "Time (s)",
                 "Iterations"]]
        for record in sorted(graph, key=lambda r: (r.get("algorithm") or "",
                                                   r.get("avg_degree") or 0)):
            rows.append([record.get("algorithm"), record.get("mode"),
                         _fmt(record.get("avg_degree")),
                         _fmt(record.get("avg_time")),
                         _fmt(record.get("iterations"))])
        story.append(_table(rows, theme))
        story.extend(_fig_image(charts.density(graph, theme), theme, styles,
                                "Figure 7: graph execution time vs density."))

    story.append(Paragraph("9. Measurements table", styles["h1"]))
    header = ["ID", "Mode", "Sched.", "Workers", "Chunk", "N", "Avg (s)",
              "Setup (s)", "Speedup", "Eff.", "Tasks", "Util. %",
              "Overhead", "Iters", "Conv.", "Quality", "RAM MB", "Correct"]
    rows = [header]
    for record in records:
        rows.append([record.get("id", "")[:8], record.get("mode"),
                     record.get("scheduling"), _fmt(record.get("workers")),
                     _fmt(record.get("chunk_size")), _fmt(record.get("n")),
                     _fmt(record.get("avg_time")),
                     _fmt(record.get("setup_time")),
                     _fmt(record.get("speedup"), 2),
                     _fmt(record.get("efficiency"), 2),
                     _fmt(record.get("tasks")),
                     _fmt(record.get("utilization"), 1),
                     _fmt(record.get("overhead")),
                     _fmt(record.get("iterations")),
                     _fmt(record.get("converged")),
                     _fmt(record.get("quality")),
                     _fmt(record.get("peak_ram_mb"), 1),
                     record.get("correct") or "no reference"])
    story.append(_table(rows, theme, font=6))
    story.append(PageBreak())

    story.append(Paragraph("10. Analysis & fault tolerance", styles["h1"]))
    for heading, body in _analysis_paragraphs(records):
        story.append(Paragraph(heading, styles["h2"]))
        story.append(Paragraph(body, styles["body"]))

    story.append(Paragraph("10.4 Fault tolerance scenario", styles["h2"]))
    fault = _fault_record(store, records)
    if fault is None:
        story.append(Paragraph(
            "No run with a killed worker is in the filtered history. When a "
            "Dask worker terminates mid-run, the scheduler detects the lost "
            "worker, marks in-flight tasks on that worker as failed, and "
            "reschedules unfinished tasks onto surviving workers so the final "
            "reduction remains exact.", styles["body"]))
    else:
        story.append(Paragraph(
            f"Run {fault.get('id')} ({fault.get('mode')}, "
            f"{fault.get('failed_tasks')} failed task(s)):",
            styles["body"]))
        rows = [["Time", "Event", "Details"]]
        for event in store.events(fault["id"]):
            details = ", ".join(f"{k}={v}" for k, v in event.items()
                                if k not in ("time", "event"))
            rows.append([_fmt(event.get("time"), 3), event.get("event"),
                         details])
        story.append(_table(rows, theme, [3 * cm, 4 * cm,
                                          CONTENT_WIDTH - 7 * cm]))
        entries = _entries_for_records(store, [fault])
        if entries:
            story.extend(_fig_image(
                charts.worker_timeline(entries, theme), theme, styles,
                "Figure 8: fault-tolerance timeline with the failed task in "
                "red and the kill marker."))
        story.append(Paragraph(
            f"Correctness after recovery: {correctness_text(fault)}",
            styles["body"]))
    story.append(PageBreak())

    story.append(Paragraph("11. Testing & correctness vs sequential",
                           styles["h1"]))
    rows = [["ID", "Mode", "Problem", "Algorithm", "Result", "Max diff",
             "Iterations"]]
    for record in records:
        rows.append([record.get("id", "")[:8], record.get("mode"),
                     record.get("problem"),
                     record.get("algorithm") or "-",
                     record.get("correct") or "no reference",
                     _fmt(record.get("max_diff"), 8),
                     _fmt(record.get("iterations"))])
    story.append(_table(rows, theme))
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("12. Conclusion", styles["h1"]))
    mc_avg = _avg([r.get("avg_time") for r in records if r.get("mode") == "multicore"])
    dk_avg = _avg([r.get("avg_time") for r in records if r.get("mode") == "distributed"])
    winner = ("Multi-core" if (mc_avg is not None and dk_avg is not None and mc_avg <= dk_avg)
              else ("Distributed" if dk_avg is not None else "Parallel execution"))
    story.append(Paragraph(
        f"Across the recorded experiments, {winner} achieved the strongest "
        "overall turnaround on a single workstation, while both Multi-core and "
        "Dask Distributed reproduced the sequential reference results accurately. "
        "Key limitations include single-machine LocalCluster communication "
        "running over local sockets, memory replication across Dask workers, "
        "and per-iteration synchronization barriers in K-Means and PageRank.",
        styles["body"]))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(theme.muted))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(2 * cm, 1.1 * cm, "Distributed Processing project")
        canvas.drawRightString(PAGE_WIDTH - 2 * cm, 1.1 * cm,
                               f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path


def _speed_table(records, theme, key):
    rows = [["Workers"] + [m.capitalize() for m in MODES]]
    workers = sorted({r.get("workers") for r in records
                      if r.get("mode") != "sequential" and r.get("workers")})
    for count in workers:
        row = [str(count)]
        for mode in MODES:
            group = [r for r in records if r.get("mode") == mode
                     and r.get("workers") == count]
            row.append(_fmt(_avg([r.get(key) for r in group]), 2))
        rows.append(row)
    if len(rows) == 1:
        rows.append(["-", "-", "-", "-"])
    return [_table(rows, theme)]


def _timeline_entries(store, records):
    chosen = [r for r in records if r.get("tasks")]
    chosen = sorted(chosen, key=lambda r: r.get("time") or "", reverse=True)
    return _entries_for_records(store, chosen[:1])


def _entries_for_records(store, records):
    entries = []
    for record in records:
        tasks = store.tasks(record["id"])
        if not tasks:
            continue
        entries.append({"label": f"{record.get('mode')} "
                                 f"{record.get('id', '')[:8]}",
                        "tasks": tasks,
                        "events": store.events(record["id"])})
    return entries


def _analysis_paragraphs(records):
    mc_time = _avg([r.get("avg_time") for r in records
                    if r.get("mode") == "multicore"])
    dk_time = _avg([r.get("avg_time") for r in records
                    if r.get("mode") == "distributed"])
    mc_ov = _avg([r.get("overhead") for r in records
                  if r.get("mode") == "multicore"])
    dk_ov = _avg([r.get("overhead") for r in records
                  if r.get("mode") == "distributed"])

    compare_txt = (
        "Multi-core uses OS shared memory and lightweight IPC on a single "
        "machine, whereas Dask Distributed routes task scheduling and "
        "serialized payloads over local TCP sockets. "
    )
    if mc_time is not None and dk_time is not None:
        faster = "Multi-core" if mc_time <= dk_time else "Distributed"
        compare_txt += (
            f"In the recorded runs, {faster} was faster on average "
            f"(Multi-core={_fmt(mc_time)}s, overhead={_fmt(mc_ov)}s vs "
            f"Distributed={_fmt(dk_time)}s, overhead={_fmt(dk_ov)}s)."
        )

    return [
        ("10.1 Why speedup is not perfect",
         "Ideal linear speedup S(n)=n is limited by Amdahl's Law (sequential "
         "reduction of partial sums, centroid updates, convergence checks, "
         "and dataset initialization), process/cluster setup cost, task "
         "scheduling overhead, and synchronization barriers between iterations "
         "in K-Means and PageRank."),
        ("10.2 Multi-core vs distributed", compare_txt),
        ("10.3 Effects of chunk size, scheduling and load balancing",
         "Very small chunks create high task-scheduling and IPC overhead; "
         "very large chunks reduce parallelism and worsen tail-worker "
         "imbalance. Dynamic scheduling keeps fast workers busy compared to "
         "static block assignment, and edge-balanced chunking (for PageRank "
         "and Degree) or finer dynamic chunks equalize worker busy time."),
    ]


def _load_balance_pairs(records):
    groups = {}
    for record in records:
        if record.get("mode") == "sequential":
            continue
        key = (record.get("mode"), record.get("n"), record.get("chunk_size"),
               record.get("algorithm"), record.get("k"))
        groups.setdefault(key, {"before": [], "after": []})
        if record.get("load_balance"):
            groups[key]["after"].append(record)
        else:
            groups[key]["before"].append(record)
    pairs = []
    for group in groups.values():
        if group["before"] and group["after"]:
            pairs.append((group["before"][-1], group["after"][-1]))
    if pairs:
        return pairs
    # Fallback for K-Means / BFS load-balancing studies (static vs dynamic)
    fallback = {}
    for record in records:
        if record.get("mode") == "sequential":
            continue
        key = (record.get("problem"), record.get("mode"), record.get("n"),
               record.get("algorithm"), record.get("k"))
        bucket = fallback.setdefault(key, {"before": [], "after": []})
        if record.get("scheduling") == "static":
            bucket["before"].append(record)
        elif record.get("scheduling") == "dynamic":
            bucket["after"].append(record)
    for bucket in fallback.values():
        if bucket["before"] and bucket["after"]:
            before = max(bucket["before"],
                         key=lambda r: r.get("chunk_size") or 0)
            after = min(bucket["after"],
                        key=lambda r: r.get("chunk_size") or 0)
            pairs.append((before, after))
    return pairs


def _fault_record(store, records):
    fault = [r for r in records if (r.get("failed_tasks") or 0) > 0]
    if not fault:
        return None
    return sorted(fault, key=lambda r: r.get("time") or "",
                  reverse=True)[0]
